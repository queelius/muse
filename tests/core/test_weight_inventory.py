"""Tests for muse.core.weight_inventory and managed/external weight ownership."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from muse.core import catalog, catalog_pull, config
from muse.core.catalog_remove import remove
from muse.core.catalog_store import _read_catalog, _reset_read_catalog_cache
from muse.core.provenance import model_revision, revision_headers
from muse.core.storage import inspect_storage
from muse.core.weight_inventory import (
    ObservedFile,
    ProvenanceRecord,
    WeightCandidate,
    create_manifest,
    files_generation,
    locate_weights,
    register_adapter,
    registered_adapters,
    scan_roots,
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# Handoff core scenario: two roots, unavailable root, replaced shard, no splice
# ---------------------------------------------------------------------------


def test_two_roots_unavailable_root_and_replaced_shard_never_splices(tmp_path):
    """Core handoff scenario: split GGUF under two roots, one root goes offline,
    a shard on the second root is replaced with different bytes, and a third
    incomplete copy exists. The inventory must retain stale records, report
    unverified/mismatch honestly, and never splice shards across sets."""
    root_a = tmp_path / "root_a"
    root_b = tmp_path / "root_b"
    cache_path = tmp_path / "inventory.json"

    pair_a = root_a / "qwen4"
    pair_b = root_b / "qwen4"
    incomplete_b = root_b / "qwen4-partial"
    pair_a.mkdir(parents=True)
    pair_b.mkdir(parents=True)
    incomplete_b.mkdir(parents=True)

    s1_bytes = b"GGUF-shard-one-original"
    s2_bytes = b"GGUF-shard-two-original"

    for d in (pair_a, pair_b):
        (d / "qwen4-IQ4_XS-00001-of-00002.gguf").write_bytes(s1_bytes)
        (d / "qwen4-IQ4_XS-00002-of-00002.gguf").write_bytes(s2_bytes)
    # Incomplete set on root_b (only shard 1) must never be spliced with shard 2 elsewhere.
    (incomplete_b / "qwen4-IQ4_XS-00001-of-00002.gguf").write_bytes(s1_bytes)

    manifest, _ = create_manifest(
        pair_a / "qwen4-IQ4_XS-00001-of-00002.gguf",
        base_model="Qwen/Qwen4-Base",
        recipe="shellgate-run-42",
    )

    # First scan with verify=True caches root_a and root_b observations + hashes.
    initial = locate_weights(
        [root_a, root_b], query="IQ4_XS", verify=True, cache_path=cache_path,
    )
    assert [r.status for r in initial.roots] == ["ok", "ok"]
    by_dir = {c.directory: c for c in initial.candidates}
    assert by_dir[str(pair_a)].complete is True
    assert by_dir[str(pair_a)].verification == "verified"
    assert by_dir[str(pair_b)].complete is True
    assert by_dir[str(pair_b)].verification == "verified"
    assert by_dir[str(incomplete_b)].complete is False
    assert by_dir[str(incomplete_b)].missing_files == ("qwen4-IQ4_XS-00002-of-00002.gguf",)

    # Simulate root_a becoming unavailable (drive unplugged / renamed away)
    # and shard 2 on root_b being replaced with new bytes of the SAME size.
    root_a_offline = tmp_path / "root_a_offline"
    root_a.rename(root_a_offline)
    replaced_s2 = b"GGUF-shard-two-REPLACED"
    assert len(replaced_s2) == len(s2_bytes)
    target_s2 = pair_b / "qwen4-IQ4_XS-00002-of-00002.gguf"
    tmp_swap = pair_b / ".swap"
    tmp_swap.write_bytes(replaced_s2)
    tmp_swap.replace(target_s2)  # new inode + ctime, same size

    # Routine scan (verify=False): root_a is retained as stale, root_b's replaced
    # shard is reported as unverified (cached hash invalidated by new inode/ctime!).
    routine = locate_weights(
        [root_a, root_b], query="IQ4_XS", verify=False, cache_path=cache_path,
    )
    roots_by_path = {r.configured_path: r for r in routine.roots}
    assert roots_by_path[str(root_a)].status == "missing"
    assert roots_by_path[str(root_b)].status == "ok"

    routine_by_dir = {c.directory: c for c in routine.candidates}
    assert routine_by_dir[str(pair_a)].stale is True
    assert routine_by_dir[str(pair_b)].stale is False
    assert routine_by_dir[str(pair_b)].complete is True
    assert routine_by_dir[str(pair_b)].verification == "unverified"

    # Manifest-verified lookup catches the byte mismatch on root_b and keeps
    # root_a's stale cached candidate visible without falsely splicing shards.
    checked = locate_weights(
        [root_a, root_b], manifest=manifest, verify=True, cache_path=cache_path,
    )
    checked_by_dir = {c.directory: c for c in checked.candidates}
    assert checked_by_dir[str(pair_a)].stale is True
    assert checked_by_dir[str(pair_b)].verification == "mismatch"
    assert checked_by_dir[str(incomplete_b)].complete is False
    assert checked_by_dir[str(incomplete_b)].verification == "partial"

    # Bring root_a back online -> verified match found without copying anything!
    root_a_offline.rename(root_a)
    recovered = locate_weights(
        [root_a, root_b], manifest=manifest, verify=True, cache_path=cache_path,
    )
    rec_by_dir = {c.directory: c for c in recovered.candidates}
    assert rec_by_dir[str(pair_a)].stale is False
    assert rec_by_dir[str(pair_a)].complete is True
    assert rec_by_dir[str(pair_a)].verification == "verified"
    assert rec_by_dir[str(pair_a)].provenance.base_model == "Qwen/Qwen4-Base"
    assert rec_by_dir[str(pair_b)].verification == "mismatch"


def test_linux_unmounted_mountpoint_retains_stale_entries(tmp_path):
    """When a previously populated mountpoint changes st_dev and appears empty,
    report status='unmounted' and retain last-known entries instead of retiring them."""
    mount_dir = tmp_path / "hdd"
    mount_dir.mkdir()
    (mount_dir / "archive.gguf").write_bytes(b"GGUF-hdd-bytes")
    cache_path = tmp_path / "cache.json"

    first = scan_roots([mount_dir], cache_path=cache_path)
    assert first.roots[0].status == "ok"
    assert len(first.candidates) == 1

    # Remove file and simulate an unmounted mountpoint stub by altering the
    # recorded device ID in the cache (as Linux does when the drive unmounts
    # and the empty directory falls back to the parent filesystem's st_dev).
    (mount_dir / "archive.gguf").unlink()
    raw_cache = json.loads(cache_path.read_text(encoding="utf-8"))
    raw_cache["roots"][str(mount_dir)]["dev"] += 999999
    raw_cache["roots"][str(mount_dir)]["is_mount"] = True
    cache_path.write_text(json.dumps(raw_cache), encoding="utf-8")

    second = scan_roots([mount_dir], cache_path=cache_path)
    assert second.roots[0].status == "unmounted"
    assert len(second.candidates) == 1
    assert second.candidates[0].stale is True

    # Conversely, a clean deletion on the SAME device retires the missing file.
    raw_cache = json.loads(cache_path.read_text(encoding="utf-8"))
    raw_cache["roots"][str(mount_dir)]["dev"] = mount_dir.stat().st_dev
    cache_path.write_text(json.dumps(raw_cache), encoding="utf-8")
    third = scan_roots([mount_dir], cache_path=cache_path)
    assert third.roots[0].status == "ok"
    assert third.candidates == ()


def test_root_symlink_resolved_but_nested_escape_symlink_ignored(tmp_path):
    real_root = tmp_path / "seagate"
    real_root.mkdir()
    (real_root / "local.gguf").write_bytes(b"GGUF-seagate")

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.gguf").write_bytes(b"GGUF-outside")
    (real_root / "escape.gguf").symlink_to(outside / "secret.gguf")

    # Root itself is a symlink (e.g. Shellgate -> Seagate): must resolve cleanly.
    link_root = tmp_path / "shellgate-link"
    link_root.symlink_to(real_root, target_is_directory=True)

    snap = scan_roots([link_root])
    assert snap.roots[0].status == "ok"
    assert snap.roots[0].resolved_path == str(real_root.resolve())
    names = [c.name for c in snap.candidates]
    assert names == ["local"]


# ---------------------------------------------------------------------------
# Artifact-agnostic discovery: projectors, safetensors, LoRAs, HF snapshots,
# optional sidecars, and Git provenance
# ---------------------------------------------------------------------------


def test_discovers_projectors_safetensors_loras_hf_and_sidecars(tmp_path):
    root = tmp_path / "models"
    root.mkdir()

    # Vision projector (mmproj) is visible, not dropped!
    (root / "mmproj-F16.gguf").write_bytes(b"GGUF-mmproj")

    # Indexed safetensors with one missing shard.
    st_dir = root / "qwen-st"
    st_dir.mkdir()
    (st_dir / "config.json").write_text('{"model_type": "qwen2"}', encoding="utf-8")
    (st_dir / "model-00001-of-00002.safetensors").write_bytes(b"st-1")
    (st_dir / "model.safetensors.index.json").write_text(
        json.dumps({
            "weight_map": {
                "a": "model-00001-of-00002.safetensors",
                "b": "model-00002-of-00002.safetensors",
            }
        }),
        encoding="utf-8",
    )

    # LoRA adapter directory with adapter_config.json.
    lora_dir = root / "my-lora"
    lora_dir.mkdir()
    (lora_dir / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "org/base-xl", "r": 16}),
        encoding="utf-8",
    )
    (lora_dir / "adapter_model.safetensors").write_bytes(b"lora-weights")

    # HF cache snapshot with internal relative symlink to blobs/.
    commit = "a" * 40
    hf_repo = root / "models--org--demo"
    blobs = hf_repo / "blobs"
    snap_dir = hf_repo / "snapshots" / commit
    blobs.mkdir(parents=True)
    snap_dir.mkdir(parents=True)
    blob_bytes = b"hf-blob-weights"
    blob_file = blobs / _sha256(blob_bytes)
    blob_file.write_bytes(blob_bytes)
    (snap_dir / "config.json").write_text("{}", encoding="utf-8")
    (snap_dir / "model.safetensors").symlink_to(
        os.path.relpath(blob_file, snap_dir),
    )

    # Custom artifact declared via optional sidecar manifest with extra metadata.
    custom_dir = root / "custom-ft"
    custom_dir.mkdir()
    wfile = custom_dir / "weights.bin"
    wfile.write_bytes(b"custom-binary-weights")
    manifest, sidecar = create_manifest(
        wfile,
        name="custom-ft-v1",
        base_model="meta/llama",
        recipe="dpo-epoch3",
        extra={"team": "shellgate", "quant": "custom"},
        write_sidecar=True,
    )
    assert sidecar is not None and sidecar.exists()

    snap = scan_roots([root], verify=True)
    by_name = {c.name: c for c in snap.candidates}

    assert by_name["mmproj-F16"].format == "gguf_projector"
    assert by_name["mmproj-F16"].files[0].role == "projector"

    assert by_name["qwen-st"].format == "safetensors"
    assert by_name["qwen-st"].complete is False
    assert by_name["qwen-st"].missing_files == ("model-00002-of-00002.safetensors",)

    assert by_name["my-lora"].format == "lora_adapter"
    assert by_name["my-lora"].complete is True
    assert by_name["my-lora"].provenance.base_model == "org/base-xl"

    assert commit not in by_name
    assert by_name["org/demo"].format == "safetensors"
    assert by_name["org/demo"].complete is True
    assert by_name["org/demo"].provenance.kind == "hf"
    assert by_name["org/demo"].provenance.repo == "org/demo"
    assert by_name["org/demo"].provenance.commit == commit

    assert by_name["custom-ft-v1"].complete is True
    assert by_name["custom-ft-v1"].verification == "verified"
    assert by_name["custom-ft-v1"].provenance.recipe == "dpo-epoch3"
    assert by_name["custom-ft-v1"].provenance.extra["team"] == "shellgate"


def test_hf_skips_no_exist_sentinels_and_names_snapshot_dirs_friendly(tmp_path):
    """HF `.no_exist` marker dirs are skipped; snapshot root dirs use repo name
    while component subdirs (e.g. `speech_tokenizer`, `unet`) keep their names."""
    root = tmp_path / "hf-cache"
    commit = "c" * 40
    repo_dir = root / "models--Qwen--Qwen3-TTS-12Hz-1.7B-VoiceDesign"

    # Empty 0-byte sentinel files created by huggingface_hub under .no_exist/
    no_exist_dir = repo_dir / ".no_exist" / commit
    no_exist_dir.mkdir(parents=True)
    (no_exist_dir / "model.safetensors").write_bytes(b"")
    (no_exist_dir / "ghost.gguf").write_bytes(b"")
    (no_exist_dir / "config.json").write_bytes(b"")

    # Real snapshot root (indexed safetensors) + nested component subdir.
    snap_dir = repo_dir / "snapshots" / commit
    sub_dir = snap_dir / "speech_tokenizer"
    sub_dir.mkdir(parents=True)
    (snap_dir / "config.json").write_text("{}", encoding="utf-8")
    (snap_dir / "model-00001-of-00001.safetensors").write_bytes(b"main-weights")
    (snap_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "model-00001-of-00001.safetensors"}}),
        encoding="utf-8",
    )
    (sub_dir / "config.json").write_text("{}", encoding="utf-8")
    (sub_dir / "model.safetensors").write_bytes(b"tokenizer-weights")

    # Separate HF repo whose snapshot root is a LoRA adapter.
    lora_commit = "d" * 40
    lora_snap = root / "models--org--demo-lora" / "snapshots" / lora_commit
    lora_snap.mkdir(parents=True)
    (lora_snap / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "org/base"}),
        encoding="utf-8",
    )
    (lora_snap / "adapter_model.safetensors").write_bytes(b"lora-bytes")

    snap = scan_roots([root])
    by_name = {c.name: c for c in snap.candidates}

    assert set(by_name) == {
        "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        "speech_tokenizer",
        "org/demo-lora",
    }
    assert commit not in by_name
    assert lora_commit not in by_name
    assert all(".no_exist" not in c.directory for c in snap.candidates)

    main = by_name["Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"]
    assert main.provenance.kind == "hf"
    assert main.provenance.repo == "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
    assert main.provenance.commit == commit

    tok = by_name["speech_tokenizer"]
    assert tok.provenance.kind == "hf"
    assert tok.provenance.repo == "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
    assert tok.provenance.commit == commit

    lora = by_name["org/demo-lora"]
    assert lora.format == "lora_adapter"
    assert lora.provenance.kind == "hf"
    assert lora.provenance.repo == "org/demo-lora"
    assert lora.provenance.commit == lora_commit
    assert lora.provenance.base_model == "org/base"


def test_manifest_detects_git_commit_and_finds_renamed_copy_by_sha256(tmp_path):
    repo_dir = tmp_path / "train-repo"
    repo_dir.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo_dir, check=True)
    (repo_dir / "train.py").write_text("print('train')\n", encoding="utf-8")
    subprocess.run(["git", "add", "train.py"], cwd=repo_dir, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo_dir, check=True)
    head_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo_dir, capture_output=True, text=True, check=True,
    ).stdout.strip()

    weights_dir = tmp_path / "weights"
    weights_dir.mkdir()
    payload = b"GGUF-finetune-bytes-unique-length-12345"
    orig = weights_dir / "shellgate-q4.gguf"
    orig.write_bytes(payload)

    manifest, _ = create_manifest(orig, git_dir=repo_dir, recipe="run-7")
    assert manifest["provenance"]["git_commit"] == head_commit

    # Move & rename the file onto another root; manifest lookup finds it by SHA-256.
    hdd_dir = tmp_path / "hdd"
    hdd_dir.mkdir()
    orig.rename(hdd_dir / "renamed-copy.gguf")

    found = locate_weights([hdd_dir], manifest=manifest, verify=True)
    assert len(found.candidates) == 1
    assert found.candidates[0].verification == "verified"
    assert found.candidates[0].provenance.commit == head_commit
    assert any("different filename" in n for n in found.candidates[0].notes)


# ---------------------------------------------------------------------------
# Pluggable adapters: OllamaAdapter (read-only weights + metadata) & custom
# ---------------------------------------------------------------------------


def test_ollama_adapter_reads_oci_manifests_and_blobs_without_daemon(tmp_path):
    ollama_root = tmp_path / "ollama-models"
    blobs = ollama_root / "blobs"
    manifest_dir = ollama_root / "manifests" / "registry.ollama.ai" / "library" / "qwen3"
    blobs.mkdir(parents=True)
    manifest_dir.mkdir(parents=True)

    model_bytes = b"GGUF-ollama-model-weights"
    proj_bytes = b"GGUF-ollama-projector"
    model_sha = _sha256(model_bytes)
    proj_sha = _sha256(proj_bytes)

    (blobs / f"sha256-{model_sha}").write_bytes(model_bytes)
    (blobs / f"sha256-{proj_sha}").write_bytes(proj_bytes)

    (manifest_dir / "8b").write_text(
        json.dumps({
            "schemaVersion": 2,
            "config": {"digest": "sha256:" + ("0" * 64), "size": 42},
            "layers": [
                {
                    "mediaType": "application/vnd.ollama.image.model",
                    "digest": f"sha256:{model_sha}",
                    "size": len(model_bytes),
                },
                {
                    "mediaType": "application/vnd.ollama.image.projector",
                    "digest": f"sha256:{proj_sha}",
                    "size": len(proj_bytes),
                },
            ],
        }),
        encoding="utf-8",
    )

    snap = scan_roots([ollama_root], verify=True)
    assert snap.roots[0].status == "ok"
    assert len(snap.candidates) == 1
    cand = snap.candidates[0]
    assert cand.name == "qwen3:8b"
    assert cand.format == "gguf"
    assert cand.complete is True
    assert cand.verification == "verified"
    assert cand.provenance.kind == "ollama"
    assert cand.provenance.repo == "registry.ollama.ai/library/qwen3:8b"
    assert [f.role for f in cand.files] == ["weights", "projector"]
    assert cand.primary_path == str(blobs / f"sha256-{model_sha}")

    # Corrupting the blob on disk is flagged as mismatch on verify=True.
    (blobs / f"sha256-{model_sha}").write_bytes(b"GGUF-CORRUPTED-model-xxxx")
    bad = scan_roots([ollama_root], verify=True)
    assert bad.candidates[0].verification == "mismatch"


def test_custom_adapter_registration():
    class _MarkerAdapter:
        name = "test_marker_adapter"

        def can_handle(self, resolved_root: Path) -> bool:
            return (resolved_root / ".custom-store").exists()

        def scan(self, resolved_root, *, root_label, hash_cache, verify, now, visited_dirs):
            obs = ObservedFile(
                path=str(resolved_root / "weights.dat"),
                filename="weights.dat",
                size_bytes=12,
                present=True,
            )
            cand = WeightCandidate(
                id="loc:custom",
                name="custom-store-model",
                format="custom",
                root=root_label,
                directory=str(resolved_root),
                files=(obs,),
                total_bytes=12,
                provenance=ProvenanceRecord(kind="custom"),
                last_seen=now,
            )
            return [cand], {str(resolved_root)}, []

    before = registered_adapters()
    try:
        register_adapter(_MarkerAdapter())
        assert any(a.name == "test_marker_adapter" for a in registered_adapters())
    finally:
        # Restore original adapter list.
        from muse.core import weight_inventory

        weight_inventory._ADAPTERS[:] = list(before)


# ---------------------------------------------------------------------------
# Muse integration: managed vs external ownership, in-place pulls, relocation
# ---------------------------------------------------------------------------


def _fake_ensure_venv(venv_path: Path, creator=None) -> None:
    (venv_path / "bin").mkdir(parents=True, exist_ok=True)
    py = venv_path / "bin" / "python"
    py.write_text("#!/bin/sh\n", encoding="utf-8")
    py.chmod(0o755)


def test_in_place_file_pull_storage_provenance_relocation_and_purge(tmp_path, monkeypatch):
    """End-to-end test of the clean ownership boundary:
    - `pull(..., in_place=True)` registers external weights without copying.
    - `storage.inspect_storage()` keeps `weights_references_safe == True`.
    - `provenance.model_revision()` exposes SHA-256 + Git commit without path-name hacks.
    - Moving the folder to another root in MUSE_WEIGHT_ROOTS transparently relocates on load.
    - Replacing bytes at the path fails verification loudly.
    - `remove(..., purge=True)` removes Muse's venv while preserving external weights."""
    from muse.core.resolvers import builtin_providers

    builtin_providers()
    catalog_dir = tmp_path / "muse-catalog"
    nvme_root = tmp_path / "nvme"
    hdd_root = tmp_path / "hdd"
    model_dir = nvme_root / "qwen4-ft"
    model_dir.mkdir(parents=True)
    hdd_root.mkdir(parents=True)

    monkeypatch.setenv("MUSE_CATALOG_DIR", str(catalog_dir))
    monkeypatch.setenv("MUSE_WEIGHT_ROOTS", f"{nvme_root}{os.pathsep}{hdd_root}")
    config.reset_config()
    _reset_read_catalog_cache()

    s1 = model_dir / "qwen4-00001-of-00002.gguf"
    s2 = model_dir / "qwen4-00002-of-00002.gguf"
    s1.write_bytes(b"GGUF-part-1-contents")
    s2.write_bytes(b"GGUF-part-2-contents")

    git_commit = "b" * 40
    create_manifest(
        s1,
        name="qwen4-ft",
        base_model="Qwen/Qwen4",
        recipe="shellgate-v1",
        extra={"git_commit": git_commit, "git_repo": "github.com/spinoza/shellgate"},
        write_sidecar=True,
    )
    # Also test extensionless Ollama-style GGUF blob in-place registration!
    ollama_blob = nvme_root / ("sha256-" + _sha256(b"GGUF-ollama-raw"))
    ollama_blob.write_bytes(b"GGUF-ollama-raw")

    with (
        patch.object(catalog_pull, "ensure_venv", side_effect=_fake_ensure_venv),
        patch.object(catalog_pull, "install_into_venv"),
        patch.object(catalog_pull, "install_python_sources"),
        patch.object(catalog_pull, "dedupe_after_install"),
        patch.object(catalog_pull, "_run_automatic_storage_maintenance"),
    ):
        pulled_id = catalog_pull.pull(f"file://{s1}", model_id="qwen4-ext", in_place=True)
        blob_id = catalog_pull.pull(f"file://{ollama_blob}", model_id="ollama-ext", in_place=True)

    assert pulled_id == "qwen4-ext"
    assert blob_id == "ollama-ext"

    cat = _read_catalog()
    entry = cat["qwen4-ext"]
    assert entry["storage_mode"] == "external"
    assert entry["local_dir"] == str(model_dir.resolve())
    # Nothing was copied into Muse's managed weights directory!
    assert not (catalog_dir / "weights" / "local-gguf").exists()

    # Provenance includes both SHA-256 artifact digest AND Git commit from sidecar.
    rev = model_revision("qwen4-ext", entry, entry["manifest"])
    expected_gen = files_generation(entry["artifact_provenance"])
    assert rev.artifacts_digest == expected_gen[:16]
    assert rev.revision == git_commit
    hdrs = dict(revision_headers(rev))
    assert hdrs[b"x-muse-model-revision"] == git_commit.encode()
    assert hdrs[b"x-muse-model-artifacts"] == expected_gen[:16].encode()

    # Storage doctor treats external weights cleanly: zero unsafe-reference issues!
    report = inspect_storage(include_shared=False)
    assert report.weights_references_safe is True
    assert report.issues == ()
    assert set(report.external_models) == {"ollama-ext", "qwen4-ext"}

    # Cold-load blocker passes cleanly on original path.
    assert catalog.model_load_blocker("qwen4-ext", entry) is None

    # Move the external folder from NVMe to HDD outside Muse -> Muse relocates it via SHA-256!
    moved_dir = hdd_root / "qwen4-ft-moved"
    model_dir.rename(moved_dir)
    assert catalog.model_load_blocker("qwen4-ext", entry) is None

    loaded_kwargs = {}

    class _FakeBackend:
        def __init__(self, **kw):
            loaded_kwargs.update(kw)

    with (
        patch.object(
            catalog,
            "_import_backend_module",
            return_value=type("M", (), {"LlamaServerModel": _FakeBackend}),
        ),
    ):
        catalog.load_backend("qwen4-ext")
    assert loaded_kwargs["local_dir"] == str(moved_dir.resolve())

    # Move back and silently corrupt shard 2 -> load blocker MUST refuse!
    moved_dir.rename(model_dir)
    s2.write_bytes(b"GGUF-part-2-TAMPERED")
    blocker = catalog.model_load_blocker("qwen4-ext", entry)
    assert blocker is not None
    assert "does not match its SHA-256 receipt" in blocker

    # `remove(..., purge=True)` removes Muse's venv while preserving external weights!
    venv_path = Path(entry["venv_path"])
    assert venv_path.exists()
    remove("qwen4-ext", purge=True)
    assert not venv_path.exists()
    assert s1.exists()
    assert s2.exists()


def test_in_place_rejected_for_non_file_uri():
    from muse.core.catalog_pull import PullOptionError

    with pytest.raises(PullOptionError, match="--in-place"):
        catalog_pull.pull("hf://org/repo", in_place=True)


def test_in_place_local_directories_nested_lora_and_hf_snapshot(tmp_path, monkeypatch):
    """End-to-end external serving for non-GGUF local directories:
    - Auto-sniffed safetensors dir (embedding/text) pulled --in-place.
    - Nested diffusers dir (a_unet/model.safetensors + model_index.json) keeps
      local_dir at the artifact root, verifies nested files, and rejects tampering.
    - Local LoRA adapter dir pulled with --modality image/generation --base <id> --in-place.
    - Local HF snapshot dir with internal ../../blobs/<sha> symlinks pulled --in-place.
    - `inspect_storage()` stays clean and `remove(..., purge=True)` preserves all external files."""
    from muse.core.catalog_store import _write_catalog
    from muse.core.resolvers import builtin_providers

    builtin_providers()
    catalog_dir = tmp_path / "muse-catalog"
    models_root = tmp_path / "local-models"
    models_root.mkdir()

    monkeypatch.setenv("MUSE_CATALOG_DIR", str(catalog_dir))
    monkeypatch.setenv("MUSE_WEIGHT_ROOTS", str(models_root))
    config.reset_config()
    _reset_read_catalog_cache()

    # Pre-seed an HF-pulled base model in catalog so LoRA --base pinning works offline.
    base_commit = "a" * 40
    base_snap = catalog_dir / "weights" / "models--org--sdxl-base" / "snapshots" / base_commit
    base_venv = catalog_dir / "venvs" / "sdxl-base"
    base_snap.mkdir(parents=True)
    _fake_ensure_venv(base_venv)
    _write_catalog({
        "sdxl-base": {
            "pulled_at": "2026-12-29T00:00:00+00:00",
            "hf_repo": "org/sdxl-base",
            "revision": base_commit,
            "local_dir": str(base_snap),
            "venv_path": str(base_venv),
            "python_path": str(base_venv / "bin" / "python"),
            "enabled": True,
            "source": "hf://org/sdxl-base",
            "manifest": {
                "model_id": "sdxl-base",
                "modality": "image/generation",
                "hf_repo": "org/sdxl-base",
                "revision": base_commit,
                "backend_path": (
                    "muse.modalities.image_generation.runtimes.diffusers"
                    ":DiffusersText2ImageModel"
                ),
                "capabilities": {},
            },
        }
    })

    # 1. Auto-sniffed safetensors directory (embedding/text)
    emb_dir = models_root / "bge-local"
    emb_dir.mkdir()
    (emb_dir / "sentence_transformers_config.json").write_text("{}", encoding="utf-8")
    (emb_dir / "config.json").write_text('{"model_type": "bert"}', encoding="utf-8")
    (emb_dir / "model.safetensors").write_bytes(b"LOCAL-EMBED-WEIGHTS")

    # 2. Nested diffusers directory (first file alphabetically is inside a_unet/)
    diff_dir = models_root / "sdxl-nested"
    unet_dir = diff_dir / "a_unet"
    unet_dir.mkdir(parents=True)
    (diff_dir / "model_index.json").write_text(
        '{"_class_name": "StableDiffusionXLPipeline"}', encoding="utf-8",
    )
    unet_weights = unet_dir / "model.safetensors"
    unet_weights.write_bytes(b"NESTED-UNET-WEIGHTS")

    # 3. Local LoRA adapter directory
    lora_dir = models_root / "pixel-lora"
    lora_dir.mkdir()
    (lora_dir / "adapter_config.json").write_text('{"r": 16}', encoding="utf-8")
    lora_weights = lora_dir / "adapter_model.safetensors"
    lora_weights.write_bytes(b"LOCAL-LORA-WEIGHTS")

    # 4. Local HF snapshot directory with internal relative symlinks to ../../blobs/<sha>
    hf_commit = "f" * 40
    hf_repo = models_root / "models--org--audiobox-local"
    blobs = hf_repo / "blobs"
    snap_dir = hf_repo / "snapshots" / hf_commit
    blobs.mkdir(parents=True)
    snap_dir.mkdir(parents=True)
    blob_bytes = b"HF-AUDIOBOX-BLOB-BYTES"
    blob_file = blobs / _sha256(blob_bytes)
    blob_file.write_bytes(blob_bytes)
    (snap_dir / "config.json").write_text("{}", encoding="utf-8")
    (snap_dir / "model.safetensors").symlink_to(os.path.relpath(blob_file, snap_dir))

    with (
        patch.object(catalog_pull, "ensure_venv", side_effect=_fake_ensure_venv),
        patch.object(catalog_pull, "install_into_venv"),
        patch.object(catalog_pull, "install_python_sources"),
        patch.object(catalog_pull, "dedupe_after_install"),
        patch.object(catalog_pull, "_run_automatic_storage_maintenance"),
    ):
        emb_id = catalog_pull.pull(f"file://{emb_dir}", in_place=True)
        diff_id = catalog_pull.pull(
            f"file://{diff_dir}", modality="image/generation", in_place=True,
        )
        lora_id = catalog_pull.pull(
            f"file://{lora_dir}",
            modality="image/generation",
            base_override="sdxl-base",
            in_place=True,
        )
        hf_id = catalog_pull.pull(
            f"file://{snap_dir}", modality="audio/quality", in_place=True,
        )

    assert emb_id == "bge-local"
    assert diff_id == "sdxl-nested"
    assert lora_id == "pixel-lora"
    assert hf_id == "audiobox-local"

    cat = _read_catalog()

    # Nested diffusers directory MUST record the artifact root, NOT a_unet/!
    assert cat[diff_id]["local_dir"] == str(diff_dir.resolve())
    assert cat[diff_id]["storage_mode"] == "external"
    assert cat[emb_id]["local_dir"] == str(emb_dir.resolve())
    assert cat[lora_id]["local_dir"] == str(lora_dir.resolve())
    assert cat[lora_id]["base_override"] == "sdxl-base"
    assert cat[hf_id]["local_dir"] == str(snap_dir.resolve())

    # Nothing copied into Muse's managed local-dir store!
    assert not (catalog_dir / "weights" / "local-dir").exists()

    # Cold-load blockers pass cleanly for all four external directories.
    for mid in (emb_id, diff_id, lora_id, hf_id):
        assert catalog.model_load_blocker(mid, cat[mid]) is None

    # Provenance surfaces HF snapshot commit + SHA-256 digest and LoRA base component.
    hf_rev = model_revision(hf_id, cat[hf_id], cat[hf_id]["manifest"])
    assert hf_rev.revision == hf_commit
    assert hf_rev.artifacts_digest == files_generation(cat[hf_id]["artifact_provenance"])[:16]

    lora_rev = model_revision(lora_id, cat[lora_id], cat[lora_id]["manifest"])
    assert any(c.role == "base" and c.revision == base_commit for c in lora_rev.components)

    # Storage report stays completely clean.
    report = inspect_storage(include_shared=False)
    assert report.weights_references_safe is True
    assert report.issues == ()
    assert set(report.external_models) == {emb_id, diff_id, lora_id, hf_id}

    # Tampering a nested file (a_unet/model.safetensors) with the SAME byte length
    # is caught by SHA-256 verification!
    tampered = b"NESTED-UNET-TAMPER!"
    assert len(tampered) == len(b"NESTED-UNET-WEIGHTS")
    tmp_swap = unet_dir / ".swap"
    tmp_swap.write_bytes(tampered)
    tmp_swap.replace(unet_weights)
    blocker = catalog.model_load_blocker(diff_id, cat[diff_id])
    assert blocker is not None
    assert "does not match its SHA-256 receipt" in blocker

    # `remove(..., purge=True)` removes Muse's venv while preserving external directories!
    for mid, preserved_file in (
        (emb_id, emb_dir / "model.safetensors"),
        (diff_id, unet_weights),
        (lora_id, lora_weights),
        (hf_id, blob_file),
    ):
        venv_path = Path(cat[mid]["venv_path"])
        assert venv_path.exists()
        remove(mid, purge=True)
        assert not venv_path.exists()
        assert preserved_file.exists()


# ---------------------------------------------------------------------------
# Offline CLI & generated admin operation handlers
# ---------------------------------------------------------------------------


def test_weights_offline_cli_list_manifest_and_verify(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from muse.cli import app

    catalog_dir = tmp_path / "catalog"
    root = tmp_path / "weights"
    root.mkdir()
    gguf = root / "tiny-q4.gguf"
    gguf.write_bytes(b"GGUF-cli-test-bytes")

    monkeypatch.setenv("MUSE_CATALOG_DIR", str(catalog_dir))
    monkeypatch.setenv("MUSE_WEIGHT_ROOTS", str(root))
    config.reset_config()

    runner = CliRunner()

    # 1. muse weights list --offline --json
    res_list = runner.invoke(app, ["weights", "list", "--offline", "--json"])
    assert res_list.exit_code == 0, res_list.output
    data = json.loads(res_list.output)
    assert len(data["candidates"]) == 1
    assert data["candidates"][0]["name"] == "tiny-q4"

    # 2. muse weights manifest <target> --write --offline --json
    res_man = runner.invoke(
        app,
        ["weights", "manifest", str(gguf), "--recipe", "smoke", "--write", "--offline", "--json"],
    )
    assert res_man.exit_code == 0, res_man.output
    man_data = json.loads(res_man.output)
    sidecar = Path(man_data["sidecar_path"])
    assert sidecar.exists()

    # 3. muse weights verify <sidecar> --offline --json -> exit 0
    res_ok = runner.invoke(app, ["weights", "verify", str(sidecar), "--offline", "--json"])
    assert res_ok.exit_code == 0, res_ok.output
    assert json.loads(res_ok.output)["ok"] is True

    # 4. Tamper bytes -> muse weights verify <sidecar> --offline --json -> exit 1
    gguf.write_bytes(b"GGUF-cli-TAMPERED!!")
    res_bad = runner.invoke(app, ["weights", "verify", str(sidecar), "--offline", "--json"])
    assert res_bad.exit_code == 1, res_bad.output
    assert json.loads(res_bad.output)["ok"] is False


def test_weights_admin_http_routes(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from muse.admin.errors import install_admin_error_handler
    from muse.admin.routes import build_admin_router
    from muse.core.auth_middleware import AuthAdmissionMiddleware

    token = "weights-route-token"
    headers = {"Authorization": f"Bearer {token}"}
    root = tmp_path / "weights"
    root.mkdir()
    gguf = root / "http-model.gguf"
    gguf.write_bytes(b"GGUF-http-bytes")

    monkeypatch.setenv("MUSE_TOKEN", token)
    monkeypatch.setenv("MUSE_WEIGHT_ROOTS", str(root))
    config.reset_config()

    app = FastAPI()
    app.add_middleware(AuthAdmissionMiddleware)
    app.include_router(build_admin_router())
    install_admin_error_handler(app)
    client = TestClient(app)

    r_list = client.get("/v1/admin/weights", headers=headers)
    assert r_list.status_code == 200, r_list.text
    assert [c["name"] for c in r_list.json()["candidates"]] == ["http-model"]

    r_man = client.post(
        "/v1/admin/weights/manifest",
        headers=headers,
        json={"target": str(gguf), "write": True},
    )
    assert r_man.status_code == 200, r_man.text
    sidecar = r_man.json()["sidecar_path"]
    assert sidecar and Path(sidecar).exists()

    r_ver = client.post(
        "/v1/admin/weights/verify",
        headers=headers,
        json={"target": sidecar},
    )
    assert r_ver.status_code == 200, r_ver.text
    assert r_ver.json()["ok"] is True
