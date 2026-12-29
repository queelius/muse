"""Tests for muse.core.resolvers_file (local file:// GGUF drop-in resolver)."""
from __future__ import annotations

import errno
import hashlib
import importlib
from pathlib import Path
from unittest.mock import patch

import pytest

from muse.core import config
from muse.core.curated import find_curated
from muse.core.resolvers import (
    ResolverError,
    _reset_registry_for_tests,
    get_resolver,
    register_resolver,
    resolve,
    search,
)
from muse.core.resolvers_file import FileResolver
from muse.core.runtime_helpers import GGUF_DEFAULT_CONTEXT_LENGTH


@pytest.fixture(autouse=True)
def _clean_registry():
    _reset_registry_for_tests()
    register_resolver(FileResolver())
    yield
    _reset_registry_for_tests()


def test_import_registers_file_resolver():
    _reset_registry_for_tests()
    from muse.core import resolvers_file

    importlib.reload(resolvers_file)
    assert isinstance(
        get_resolver("file:///tmp/model.gguf"), resolvers_file.FileResolver
    )


def test_resolve_single_gguf_file_and_stage(tmp_path):
    src = tmp_path / "My_Model.Q4_K_M.gguf"
    payload = b"GGUF" + b"\x00" * 2048
    src.write_bytes(payload)
    expected_sha = hashlib.sha256(payload).hexdigest()

    rm = resolve(f"file://{src}")
    assert rm.backend_path == (
        "muse.modalities.chat_completion.runtimes.llama_server:LlamaServerModel"
    )
    m = rm.manifest
    assert m["model_id"] == "my-model.q4-k-m"
    assert m["modality"] == "chat/completion"
    assert m["hf_repo"] == ""
    assert m["pip_extras"] == []
    assert m["system_packages"] == []
    caps = m["capabilities"]
    assert caps["gguf_file"] == src.name
    assert caps["device"] == "auto"
    assert caps["parallel_slots"] == 1
    assert caps["context_length"] == GGUF_DEFAULT_CONTEXT_LENGTH

    assert rm.artifact_provenance == (
        {
            "kind": "file",
            "path": str(src.resolve()),
            "filename": src.name,
            "sha256": expected_sha,
            "size_bytes": len(payload),
        },
    )

    weights_cache = tmp_path / "weights"
    staged_dir = rm.download(weights_cache)
    assert staged_dir.parent == weights_cache / "local-gguf"
    assert len(staged_dir.name) == 64
    staged_file = staged_dir / src.name
    assert staged_file.exists()
    assert staged_file.read_bytes() == payload

    # Deleting the staged copy (as on `muse models remove --purge`) leaves source intact.
    staged_file.unlink()
    assert src.exists()
    assert src.read_bytes() == payload


def test_resolve_tilde_path(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    gguf = model_dir / "tiny-npc.gguf"
    gguf.write_bytes(b"GGUF-tilde")

    rm = resolve("file://~/models/tiny-npc.gguf")
    assert rm.manifest["model_id"] == "tiny-npc"
    assert rm.manifest["capabilities"]["gguf_file"] == "tiny-npc.gguf"
    assert rm.artifact_provenance[0]["path"] == str(gguf.resolve())


def test_resolve_directory_with_single_gguf(tmp_path):
    model_dir = tmp_path / "dropin"
    model_dir.mkdir()
    (model_dir / "README.md").write_text("notes")
    gguf = model_dir / "single-model.gguf"
    gguf.write_bytes(b"GGUF-dir")

    rm = resolve(f"file://{model_dir}")
    assert rm.manifest["model_id"] == "single-model"
    assert rm.manifest["capabilities"]["gguf_file"] == "single-model.gguf"


def test_resolve_split_shards_from_shard_or_directory(tmp_path):
    model_dir = tmp_path / "sharded"
    model_dir.mkdir()
    s1 = model_dir / "big-q4-00001-of-00002.gguf"
    s2 = model_dir / "big-q4-00002-of-00002.gguf"
    s1.write_bytes(b"GGUF-shard-1")
    s2.write_bytes(b"GGUF-shard-2")

    # Resolving either shard 2 or the directory yields shard 1 as primary.
    for uri in (f"file://{s2}", f"file://{model_dir}"):
        rm = resolve(uri)
        assert rm.manifest["model_id"] == "big-q4"
        assert rm.manifest["capabilities"]["gguf_file"] == s1.name
        assert rm.artifact_provenance[0]["filename"] == s1.name

        staged = rm.download(tmp_path / "cache")
        assert (staged / s1.name).read_bytes() == b"GGUF-shard-1"
        assert (staged / s2.name).read_bytes() == b"GGUF-shard-2"


def test_split_generation_survives_source_edits_and_failed_repull(tmp_path):
    src = tmp_path / "model-00001-of-00002.gguf"
    secondary = tmp_path / "model-00002-of-00002.gguf"
    src.write_bytes(b"first")
    secondary.write_bytes(b"second")
    cache = tmp_path / "cache"
    old = resolve(f"file://{src}")
    first = old.download(cache)
    assert len(old.artifact_provenance) == 2
    secondary.write_bytes(b"updated")
    newer = resolve(f"file://{src}")
    second = newer.download(cache)
    assert first != second
    assert (first / secondary.name).read_bytes() == b"second"
    assert (second / secondary.name).read_bytes() == b"updated"
    secondary.write_bytes(b"next")
    interrupted = resolve(f"file://{src}")
    secondary.write_bytes(b"changed while installing")
    with pytest.raises(ResolverError, match="changed during pull"):
        interrupted.download(cache)
    assert set(first.parent.iterdir()) == {first, second}


def test_resolve_missing_split_shard_raises(tmp_path):
    s1 = tmp_path / "broken-00001-of-00002.gguf"
    s1.write_bytes(b"GGUF-only-1")

    with pytest.raises(ResolverError, match="missing GGUF shard"):
        resolve(f"file://{s1}")


def test_resolve_directory_multiple_ggufs_raises(tmp_path):
    (tmp_path / "a.gguf").write_bytes(b"a")
    (tmp_path / "b.gguf").write_bytes(b"b")

    with pytest.raises(ResolverError, match="multiple GGUF models"):
        resolve(f"file://{tmp_path}")


def test_resolve_directory_without_gguf_raises(tmp_path):
    (tmp_path / "notes.txt").write_text("hi")

    with pytest.raises(ResolverError, match="no .gguf files"):
        resolve(f"file://{tmp_path}")


def test_resolve_rejects_invalid_paths_and_symlinks(tmp_path):
    # Missing file
    with pytest.raises(ResolverError, match="does not exist"):
        resolve(f"file://{tmp_path / 'nope.gguf'}")

    # Non-GGUF file
    other = tmp_path / "weights.safetensors"
    other.write_bytes(b"nope")
    with pytest.raises(ResolverError, match="not a .gguf file"):
        resolve(f"file://{other}")

    # Relative path
    with pytest.raises(ResolverError, match="absolute path"):
        resolve("file://relative/model.gguf")

    # Traversal segment
    with pytest.raises(ResolverError, match="traversal"):
        resolve(f"file://{tmp_path}/../model.gguf")

    # Symlink file
    real = tmp_path / "real.gguf"
    real.write_bytes(b"GGUF")
    link = tmp_path / "link.gguf"
    link.symlink_to(real)
    with pytest.raises(ResolverError, match="symlink"):
        resolve(f"file://{link}")

    # Symlink directory
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    (real_dir / "m.gguf").write_bytes(b"GGUF")
    link_dir = tmp_path / "link_dir"
    link_dir.symlink_to(real_dir, target_is_directory=True)
    with pytest.raises(ResolverError, match="symlink"):
        resolve(f"file://{link_dir}")


def test_resolve_sets_explicit_llama_server_capabilities(tmp_path):
    gguf = tmp_path / "Llama-3.2-3B-Instruct-Q4_K_M.gguf"
    gguf.write_bytes(b"GGUF-llama")

    caps = resolve(f"file://{gguf}").manifest["capabilities"]
    assert caps["parallel_slots"] == 1
    assert caps["supports_vision"] is False
    # Nothing is derived from the file name.
    assert "chat_format" not in caps
    assert "supports_tools" not in caps


def test_directory_ignores_vision_projector(tmp_path):
    (tmp_path / "model-Q4_K_M.gguf").write_bytes(b"GGUF-weights")
    (tmp_path / "mmproj-F16.gguf").write_bytes(b"GGUF-projector")
    rm = resolve(f"file://{tmp_path}")
    assert rm.manifest["capabilities"]["gguf_file"] == "model-Q4_K_M.gguf"


def test_explicit_vision_projector_is_refused(tmp_path):
    projector = tmp_path / "mmproj-F16.gguf"
    projector.write_bytes(b"GGUF-projector")
    with pytest.raises(ResolverError, match="mmproj"):
        resolve(f"file://{projector}")


def test_download_falls_back_to_copy_on_exdev(tmp_path):
    src = tmp_path / "crossfs.gguf"
    src.write_bytes(b"GGUF-cross-device")
    rm = resolve(f"file://{src}")

    with patch(
        "muse.core.resolvers_file.os.link",
        side_effect=OSError(errno.EXDEV, "Invalid cross-device link"),
    ):
        staged = rm.download(tmp_path / "weights")

    assert (staged / src.name).read_bytes() == b"GGUF-cross-device"


def test_search_scans_configured_gguf_dir(tmp_path, monkeypatch):
    gguf_dir = tmp_path / "gguf"
    gguf_dir.mkdir()
    (gguf_dir / "alpha-q4.gguf").write_bytes(b"a" * 1000)
    sub = gguf_dir / "nested"
    sub.mkdir()
    (sub / "beta-q8.gguf").write_bytes(b"b" * 2000)
    (sub / "gamma-00001-of-00002.gguf").write_bytes(b"c" * 1500)
    (sub / "gamma-00002-of-00002.gguf").write_bytes(b"d" * 1500)
    (gguf_dir / "ignore.txt").write_text("not gguf")
    (gguf_dir / "sym.gguf").symlink_to(gguf_dir / "alpha-q4.gguf")

    monkeypatch.setenv("MUSE_GGUF_DIR", str(gguf_dir))
    config.reset_config()

    all_rows = list(search("", backend="file"))
    assert [r.model_id for r in all_rows] == ["alpha-q4", "beta-q8", "gamma"]
    assert all(r.modality == "chat/completion" for r in all_rows)
    assert all(r.uri.startswith("file://") for r in all_rows)

    filtered = list(search("BETA", backend="file"))
    assert [r.model_id for r in filtered] == ["beta-q8"]

    limited = list(search("", backend="file", limit=2))
    assert len(limited) == 2

    wrong_mod = list(search("", backend="file", modality="audio/speech"))
    assert wrong_mod == []

    # Missing directory returns empty rather than raising.
    monkeypatch.setenv("MUSE_GGUF_DIR", str(tmp_path / "does-not-exist"))
    assert list(search("", backend="file")) == []


def test_pull_uri_as_error_mentions_file_scheme():
    from muse.core.catalog_pull import pull

    with pytest.raises(ValueError, match=r"file://"):
        pull("bare-id", model_id="custom-id")


def test_file_pull_persists_catalog_without_hf_seed(tmp_path, monkeypatch):
    """End-to-end pull of a file:// URI writes a valid catalog.json without calling seed_repo."""
    from muse.core import catalog_pull
    from muse.core.catalog_models import known_models
    from muse.core.catalog_store import _read_catalog, _reset_read_catalog_cache

    catalog_dir = tmp_path / "catalog"
    monkeypatch.setenv("MUSE_CATALOG_DIR", str(catalog_dir))
    _reset_read_catalog_cache()

    src = tmp_path / "local-npc.gguf"
    src.write_bytes(b"GGUF-local-model-bytes")

    def _fake_ensure_venv(venv_path, creator=None):
        (venv_path / "bin").mkdir(parents=True, exist_ok=True)
        (venv_path / "bin" / "python").write_text("#!/bin/sh\n")

    with (
        patch.object(catalog_pull, "ensure_venv", side_effect=_fake_ensure_venv),
        patch.object(catalog_pull, "install_into_venv"),
        patch.object(catalog_pull, "install_python_sources"),
        patch.object(catalog_pull, "dedupe_after_install"),
        patch.object(catalog_pull, "_run_automatic_storage_maintenance"),
        patch.object(
            catalog_pull, "seed_repo",
            side_effect=AssertionError("seed_repo must not be called for file:// pulls"),
        ),
    ):
        pulled_id = catalog_pull.pull(f"file://{src}")

    assert pulled_id == "local-npc"
    catalog = _read_catalog()
    entry = catalog["local-npc"]
    assert entry["source"] == f"file://{src}"
    assert "hf_repo" not in entry
    from muse.core.provenance import model_revision, revision_headers

    revision = model_revision(pulled_id, entry, entry["manifest"])
    assert revision.components[0].revision == entry["artifact_provenance"][0]["sha256"]
    assert dict(revision_headers(revision))[b"x-muse-model-artifacts"] == Path(entry["local_dir"]).name[:16].encode()
    assert entry["artifact_provenance"][0]["kind"] == "file"
    assert entry["artifact_provenance"][0]["size_bytes"] == len(b"GGUF-local-model-bytes")
    assert Path(entry["local_dir"], "local-npc.gguf").exists()
    assert "local-npc" in known_models()


def test_catalog_store_rejects_malformed_file_receipt(tmp_path, monkeypatch):
    from muse.core.catalog_store import (
        CatalogError,
        _reset_read_catalog_cache,
        _write_catalog,
    )

    monkeypatch.setenv("MUSE_CATALOG_DIR", str(tmp_path / "catalog"))
    _reset_read_catalog_cache()

    bad = {
        "bad-file": {
            "pulled_at": "2026-11-25T00:00:00+00:00",
            "local_dir": str(tmp_path),
            "venv_path": str(tmp_path),
            "python_path": str(tmp_path / "python"),
            "enabled": True,
            "source": "file:///tmp/bad.gguf",
            "artifact_provenance": [
                {
                    "kind": "file",
                    "path": "/tmp/bad.gguf",
                    "filename": "bad.gguf",
                    "sha256": "not-a-sha",
                    "size_bytes": 10,
                }
            ],
        }
    }
    with pytest.raises(CatalogError, match="sha256"):
        _write_catalog(bad)

    bad["bad-file"]["artifact_provenance"][0]["sha256"] = "a" * 64
    bad["bad-file"]["artifact_provenance"][0]["size_bytes"] = 0
    with pytest.raises(CatalogError, match="size_bytes"):
        _write_catalog(bad)


def test_curated_borrowed_stars_v21_entries():
    expected = {
        "borrowed-stars-npc-qwen3.5-0.8b": (
            "hf://queelius/borrowed-stars-npc-qwen3.5-0.8b-32k-GGUF@q4_k_m",
            0.33,
            {
                "device": "auto",
                "memory_gb": 0.6,
                "parallel_slots": 4,
                "context_length": 2048,
            },
        ),
        "borrowed-stars-npc-lfm2.5-350m": (
            "hf://queelius/borrowed-stars-npc-lfm2.5-350m-GGUF@q4_k_m",
            0.22,
            {
                "device": "auto",
                "memory_gb": 0.45,
                "parallel_slots": 4,
                "context_length": 2048,
            },
        ),
        "borrowed-stars-npc-gemma3-1b": (
            "hf://queelius/borrowed-stars-npc-gemma3-1b-32k-GGUF@q4_k_m",
            0.50,
            {
                "device": "auto",
                "memory_gb": 0.85,
                "parallel_slots": 4,
                "context_length": 2048,
            },
        ),
    }
    for cid, (uri, size_gb, caps) in expected.items():
        entry = find_curated(cid)
        assert entry is not None, f"missing curated entry {cid}"
        assert entry.uri == uri
        assert entry.modality == "chat/completion"
        assert entry.size_gb == size_gb
        assert entry.quality_tier == "good"
        assert entry.capabilities == caps


# ---------------------------------------------------------------------------
# Local non-GGUF artifact directories (safetensors, LoRA, diffusers, HF layout)
# ---------------------------------------------------------------------------


def test_resolve_local_safetensors_dir_auto_sniff_embedding(tmp_path):
    """A sentence-transformers directory auto-sniffs as embedding/text without --modality."""
    model_dir = tmp_path / "BGE_Small_Local"
    model_dir.mkdir()
    (model_dir / "sentence_transformers_config.json").write_text("{}", encoding="utf-8")
    (model_dir / "config.json").write_text('{"model_type": "bert"}', encoding="utf-8")
    weights = model_dir / "model.safetensors"
    weights.write_bytes(b"SAFETENSORS-EMBED-BYTES")

    rm = resolve(f"file://{model_dir}")
    assert rm.manifest["modality"] == "embedding/text"
    assert rm.manifest["model_id"] == "bge-small-local"
    assert rm.manifest["hf_repo"] == ""
    assert "revision" not in rm.manifest
    assert rm.backend_path == (
        "muse.modalities.embedding_text.runtimes.sentence_transformers"
        ":SentenceTransformerModel"
    )
    assert rm.source_dir == model_dir.resolve()
    by_name = {item["filename"]: item for item in rm.artifact_provenance}
    assert set(by_name) == {
        "config.json",
        "model.safetensors",
        "sentence_transformers_config.json",
    }
    assert by_name["model.safetensors"]["sha256"] == hashlib.sha256(
        b"SAFETENSORS-EMBED-BYTES"
    ).hexdigest()

    # Managed download (in_place=False) stages under weights/local-dir/<digest>.
    staged = rm.download(tmp_path / "weights")
    assert staged.parent == tmp_path / "weights" / "local-dir"
    assert len(staged.name) == 64
    assert (staged / "model.safetensors").read_bytes() == b"SAFETENSORS-EMBED-BYTES"
    assert (staged / "config.json").read_text(encoding="utf-8") == '{"model_type": "bert"}'


def test_resolve_local_utmos_auto_sniff_and_generic_explicit_modality(tmp_path):
    """UTMOS sniffs as audio/quality; generic safetensors asks for --modality and works when given."""
    utmos_dir = tmp_path / "utmos-local"
    utmos_dir.mkdir()
    (utmos_dir / "utmos_state_dict.pt").write_bytes(b"UTMOS-PT-BYTES")

    rm_utmos = resolve(f"file://{utmos_dir}")
    assert rm_utmos.manifest["modality"] == "audio/quality"
    assert rm_utmos.backend_path == "muse.modalities.audio_quality.runtimes.utmos:UTMOSRuntime"
    assert rm_utmos.source_dir == utmos_dir.resolve()

    # Generic safetensors + config.json cannot be sniffed -> actionable error naming --modality.
    generic_dir = tmp_path / "audiobox-local"
    generic_dir.mkdir()
    (generic_dir / "config.json").write_text("{}", encoding="utf-8")
    (generic_dir / "model.safetensors").write_bytes(b"AUDIOBOX-BYTES")

    with pytest.raises(ResolverError, match=r"--modality <tag>"):
        resolve(f"file://{generic_dir}")

    rm_explicit = resolve(f"file://{generic_dir}", modality="audio/quality")
    assert rm_explicit.manifest["modality"] == "audio/quality"
    assert rm_explicit.backend_path == (
        "muse.modalities.audio_quality.runtimes.audiobox_aesthetics"
        ":AudioboxAestheticsRuntime"
    )
    assert rm_explicit.manifest["hf_repo"] == ""
    assert "revision" not in rm_explicit.manifest


def test_resolve_local_nested_diffusers_dir_preserves_subdirs_and_source_dir(tmp_path):
    """Nested directories (e.g. a_unet/model.safetensors) keep source_dir at the root."""
    diff_dir = tmp_path / "sdxl-local"
    unet_dir = diff_dir / "a_unet"
    unet_dir.mkdir(parents=True)
    (diff_dir / "model_index.json").write_text(
        '{"_class_name": "StableDiffusionXLPipeline"}', encoding="utf-8",
    )
    (unet_dir / "model.safetensors").write_bytes(b"UNET-WEIGHTS-DATA")
    (unet_dir / "config.json").write_text('{"in_channels": 4}', encoding="utf-8")

    rm = resolve(f"file://{diff_dir}", modality="image/generation")
    assert rm.manifest["modality"] == "image/generation"
    assert rm.source_dir == diff_dir.resolve()
    filenames = [item["filename"] for item in rm.artifact_provenance]
    # First entry is alphabetically under a_unet/, proving source_dir is critical!
    assert filenames[0] == "a_unet/config.json"
    assert "a_unet/model.safetensors" in filenames
    assert "model_index.json" in filenames

    staged = rm.download(tmp_path / "weights")
    assert staged.parent == tmp_path / "weights" / "local-dir"
    assert (staged / "a_unet" / "model.safetensors").read_bytes() == b"UNET-WEIGHTS-DATA"
    assert (staged / "model_index.json").exists()

    # --base is refused on a full diffusers pipeline.
    from muse.core.resolvers import UnsupportedOptionError

    with pytest.raises(UnsupportedOptionError, match="--base"):
        resolve(f"file://{diff_dir}", modality="image/generation", base_override="sdxl-base")


def test_resolve_local_lora_dir_and_reject_base_on_non_lora(tmp_path, monkeypatch):
    """Local LoRA adapter directory resolves with --modality image/generation --base <pulled-id>."""
    from muse.core.catalog_store import _reset_read_catalog_cache, _write_catalog
    from muse.core.resolvers import UnsupportedOptionError

    catalog_dir = tmp_path / "catalog"
    monkeypatch.setenv("MUSE_CATALOG_DIR", str(catalog_dir))
    _reset_read_catalog_cache()

    base_snap = catalog_dir / "weights" / "models--org--sdxl-base" / "snapshots" / ("a" * 40)
    base_snap.mkdir(parents=True)
    _write_catalog({
        "sdxl-base": {
            "pulled_at": "2026-12-29T00:00:00+00:00",
            "hf_repo": "org/sdxl-base",
            "revision": "a" * 40,
            "local_dir": str(base_snap),
            "venv_path": str(catalog_dir / "venvs" / "sdxl-base"),
            "python_path": str(catalog_dir / "venvs" / "sdxl-base" / "bin" / "python"),
            "enabled": True,
            "source": "hf://org/sdxl-base",
            "manifest": {
                "model_id": "sdxl-base",
                "modality": "image/generation",
                "hf_repo": "org/sdxl-base",
                "revision": "a" * 40,
                "backend_path": (
                    "muse.modalities.image_generation.runtimes.diffusers"
                    ":DiffusersText2ImageModel"
                ),
                "capabilities": {},
            },
        }
    })

    lora_dir = tmp_path / "my-style-lora"
    lora_dir.mkdir()
    (lora_dir / "adapter_config.json").write_text('{"r": 16}', encoding="utf-8")
    (lora_dir / "adapter_model.safetensors").write_bytes(b"LORA-ADAPTER-BYTES")

    rm = resolve(
        f"file://{lora_dir}", modality="image/generation", base_override="sdxl-base",
    )
    assert rm.manifest["modality"] == "image/generation"
    assert rm.manifest["hf_repo"] == ""
    assert rm.manifest["capabilities"]["lora_adapter"] is True
    assert rm.manifest["capabilities"]["base_model"] == "sdxl-base"
    assert rm.source_dir == lora_dir.resolve()

    # Non-LoRA embedder rejects --base.
    emb_dir = tmp_path / "emb-dir"
    emb_dir.mkdir()
    (emb_dir / "sentence_transformers_config.json").write_text("{}", encoding="utf-8")
    (emb_dir / "model.safetensors").write_bytes(b"EMB-BYTES")
    with pytest.raises(UnsupportedOptionError, match="--base"):
        resolve(f"file://{emb_dir}", base_override="sdxl-base")


def test_resolve_local_hf_snapshot_allows_blobs_symlink_and_rejects_escape(tmp_path):
    """HF cache snapshots with relative symlinks to ../../blobs/<sha> resolve cleanly;
    symlinks escaping the snapshot + blobs root are rejected."""
    import os

    commit = "e" * 40
    repo_dir = tmp_path / "models--org--demo-embed"
    blobs = repo_dir / "blobs"
    snap_dir = repo_dir / "snapshots" / commit
    blobs.mkdir(parents=True)
    snap_dir.mkdir(parents=True)

    weight_bytes = b"HF-SNAPSHOT-BLOB-WEIGHTS"
    blob_file = blobs / hashlib.sha256(weight_bytes).hexdigest()
    blob_file.write_bytes(weight_bytes)

    (snap_dir / "sentence_transformers_config.json").write_text("{}", encoding="utf-8")
    (snap_dir / "config.json").write_text('{"model_type": "bert"}', encoding="utf-8")
    (snap_dir / "model.safetensors").symlink_to(os.path.relpath(blob_file, snap_dir))

    # .no_exist sentinel dir is skipped cleanly.
    no_exist = snap_dir / ".no_exist"
    no_exist.mkdir()
    (no_exist / "ghost.safetensors").write_bytes(b"")

    rm = resolve(f"file://{snap_dir}")
    assert rm.manifest["model_id"] == "demo-embed"
    assert rm.manifest["modality"] == "embedding/text"
    assert rm.manifest["hf_repo"] == ""
    assert "revision" not in rm.manifest
    assert rm.source_dir == snap_dir.resolve()
    assert rm.weight_provenance == {
        "kind": "hf",
        "repo": "org/demo-embed",
        "commit": commit,
    }
    by_name = {item["filename"]: item for item in rm.artifact_provenance}
    assert by_name["model.safetensors"]["sha256"] == hashlib.sha256(weight_bytes).hexdigest()

    # Now add a symlink escaping outside the snapshot and blobs dir -> MUST reject!
    outside = tmp_path / "secret.safetensors"
    outside.write_bytes(b"OUTSIDE-SECRET")
    (snap_dir / "escape.safetensors").symlink_to(outside)
    with pytest.raises(ResolverError, match="escaping"):
        resolve(f"file://{snap_dir}")


def test_managed_pull_of_nested_local_dir_and_purge(tmp_path, monkeypatch):
    """Pulling a local non-GGUF directory with in_place=False stages a verified
    copy under weights/local-dir/<digest>, passes load blocker & storage doctor,
    and purge removes the managed copy while keeping the source intact."""
    from muse.core import catalog, catalog_pull
    from muse.core.catalog_remove import remove
    from muse.core.catalog_store import _read_catalog, _reset_read_catalog_cache
    from muse.core.provenance import model_revision
    from muse.core.storage import inspect_storage
    from muse.core.weight_inventory import files_generation

    catalog_dir = tmp_path / "catalog"
    monkeypatch.setenv("MUSE_CATALOG_DIR", str(catalog_dir))
    config.reset_config()
    _reset_read_catalog_cache()

    src_dir = tmp_path / "sdxl-managed"
    unet_dir = src_dir / "unet"
    unet_dir.mkdir(parents=True)
    (src_dir / "model_index.json").write_text(
        '{"_class_name": "StableDiffusionXLPipeline"}', encoding="utf-8",
    )
    (unet_dir / "model.safetensors").write_bytes(b"MANAGED-UNET-BYTES")

    def _fake_ensure_venv(venv_path, creator=None):
        (venv_path / "bin").mkdir(parents=True, exist_ok=True)
        py = venv_path / "bin" / "python"
        py.write_text("#!/bin/sh\n", encoding="utf-8")
        py.chmod(0o755)

    with (
        patch.object(catalog_pull, "ensure_venv", side_effect=_fake_ensure_venv),
        patch.object(catalog_pull, "install_into_venv"),
        patch.object(catalog_pull, "install_python_sources"),
        patch.object(catalog_pull, "dedupe_after_install"),
        patch.object(catalog_pull, "_run_automatic_storage_maintenance"),
    ):
        pulled_id = catalog_pull.pull(
            f"file://{src_dir}", modality="image/generation", in_place=False,
        )

    assert pulled_id == "sdxl-managed"
    cat = _read_catalog()
    entry = cat[pulled_id]
    assert "storage_mode" not in entry
    local_dir = Path(entry["local_dir"])
    assert local_dir.parent == catalog_dir / "weights" / "local-dir"
    assert local_dir.name == files_generation(entry["artifact_provenance"])
    assert (local_dir / "unet" / "model.safetensors").read_bytes() == b"MANAGED-UNET-BYTES"

    assert catalog.model_load_blocker(pulled_id, entry) is None
    rev = model_revision(pulled_id, entry, entry["manifest"])
    assert rev.artifacts_digest == local_dir.name[:16]

    report = inspect_storage(include_shared=False)
    assert report.weights_references_safe is True
    assert report.issues == ()

    remove(pulled_id, purge=True)
    assert not local_dir.exists()
    assert (unet_dir / "model.safetensors").exists()


def test_resolve_local_hf_snapshot_allows_shared_hub_blobs_and_rejects_escape(tmp_path):
    """Deduplicated HF hubs store blobs under `<hub>/blobs/<2hex>/<sha>`;
    snapshots linking there resolve cleanly while escapes outside still fail."""
    import os

    commit = "f" * 40
    hub_root = tmp_path / "hub"
    shared_blob_dir = hub_root / "blobs" / "ab"
    snap_dir = hub_root / "models--deepdml--faster-whisper-large-v3-turbo-ct2" / "snapshots" / commit
    shared_blob_dir.mkdir(parents=True)
    snap_dir.mkdir(parents=True)

    weight_bytes = b"CT2-WHISPER-WEIGHTS"
    blob_file = shared_blob_dir / hashlib.sha256(weight_bytes).hexdigest()
    blob_file.write_bytes(weight_bytes)

    (snap_dir / "config.json").write_text('{"alignment_heads": [[0, 1]]}', encoding="utf-8")
    (snap_dir / "vocabulary.json").write_text('{"a": 1}', encoding="utf-8")
    (snap_dir / "model.bin").symlink_to(os.path.relpath(blob_file, snap_dir))

    rm = resolve(f"file://{snap_dir}")
    assert rm.manifest["model_id"] == "faster-whisper-large-v3-turbo-ct2"
    assert rm.manifest["modality"] == "audio/transcription"
    assert rm.backend_path.endswith(":FasterWhisperModel")
    assert rm.weight_provenance == {
        "kind": "hf",
        "repo": "deepdml/faster-whisper-large-v3-turbo-ct2",
        "commit": commit,
    }

    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"SECRET")
    (snap_dir / "escape.bin").symlink_to(outside)
    with pytest.raises(ResolverError, match="escaping"):
        resolve(f"file://{snap_dir}")


def test_resolve_local_dirs_auto_sniff_st_nli_qwen3_tts_and_readme_frontmatter(tmp_path):
    """Local sentence-transformers (config_sentence_transformers.json + README),
    DeBERTa NLI, Qwen3-TTS, Klein diffusers, and Marian dirs resolve offline."""
    # 1. Sentence-Transformers with config_sentence_transformers.json + README frontmatter
    st_dir = tmp_path / "all-MiniLM-L6-v2"
    st_dir.mkdir()
    (st_dir / "config.json").write_text('{"model_type": "bert", "architectures": ["BertModel"]}', encoding="utf-8")
    (st_dir / "config_sentence_transformers.json").write_text("{}", encoding="utf-8")
    (st_dir / "README.md").write_text(
        "---\nlicense: apache-2.0\nlibrary_name: sentence-transformers\npipeline_tag: sentence-similarity\n---\n# Model\n",
        encoding="utf-8",
    )
    (st_dir / "model.safetensors").write_bytes(b"ST-BYTES")
    rm_st = resolve(f"file://{st_dir}")
    assert rm_st.manifest["modality"] == "embedding/text"
    assert rm_st.manifest["license"] == "apache-2.0"

    # 2. Tagless local DeBERTa NLI zero-shot
    nli_dir = tmp_path / "deberta-v3-large-nli"
    nli_dir.mkdir()
    (nli_dir / "config.json").write_text(
        '{"model_type": "deberta-v2", "architectures": ["DebertaV2ForSequenceClassification"], '
        '"id2label": {"0": "entailment", "1": "neutral", "2": "contradiction"}}',
        encoding="utf-8",
    )
    (nli_dir / "model.safetensors").write_bytes(b"NLI-BYTES")
    rm_nli = resolve(f"file://{nli_dir}")
    assert rm_nli.manifest["modality"] == "text/classification"
    assert rm_nli.backend_path.endswith(":HFZeroShotPipeline")
    assert rm_nli.manifest["capabilities"]["supports_zero_shot"] is True

    # 3. Local Qwen3-TTS Base directory
    tts_dir = tmp_path / "Qwen3-TTS-12Hz-1.7B-Base"
    tts_dir.mkdir()
    (tts_dir / "config.json").write_text(
        '{"model_type": "qwen3_tts", "tts_model_type": "base"}', encoding="utf-8",
    )
    (tts_dir / "model.safetensors").write_bytes(b"TTS-BYTES")
    rm_tts = resolve(f"file://{tts_dir}")
    assert rm_tts.manifest["modality"] == "audio/speech"
    assert rm_tts.backend_path.endswith(":Qwen3TTSRuntime")
    assert rm_tts.manifest["capabilities"]["mode"] == "clone"

    # 4. Local Flux2KleinPipeline dir resolves distilled presets offline (no Hub call)
    klein_dir = tmp_path / "flux2-klein-local"
    klein_dir.mkdir()
    (klein_dir / "model_index.json").write_text(
        '{"_class_name": "Flux2KleinPipeline", "is_distilled": true}', encoding="utf-8",
    )
    (klein_dir / "weights.safetensors").write_bytes(b"KLEIN-BYTES")
    rm_klein = resolve(f"file://{klein_dir}", modality="image/generation")
    assert rm_klein.backend_path.endswith(":DiffusersReferenceModel")
    assert rm_klein.manifest["capabilities"]["default_steps"] == 4
    assert rm_klein.manifest["capabilities"]["supports_guidance"] is False

    # 5. Local Marian dir reads source_lang / target_lang offline (no Hub call)
    marian_dir = tmp_path / "opus-en-es-local"
    marian_dir.mkdir()
    (marian_dir / "config.json").write_text('{"model_type": "marian"}', encoding="utf-8")
    (marian_dir / "tokenizer_config.json").write_text(
        '{"source_lang": "en", "target_lang": "es"}', encoding="utf-8",
    )
    (marian_dir / "model.safetensors").write_bytes(b"MARIAN-BYTES")
    rm_tr = resolve(f"file://{marian_dir}")
    assert rm_tr.manifest["modality"] == "text/translation"
    assert rm_tr.manifest["capabilities"]["source_language"] == "en"
    assert rm_tr.manifest["capabilities"]["target_language"] == "es"
