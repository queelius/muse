import json

from muse.core import provenance
from muse.core.provenance import (
    lookup_revision, model_revision, revision_headers, system_fingerprint,
)

SNAP = "/home/u/.muse/weights/models--Systran--faster-whisper-base/snapshots/" + "e" * 40


def test_recorded_revision_wins():
    r = model_revision("m", {"revision": "a" * 40, "local_dir": SNAP, "hf_repo": "o/r"}, {})
    assert r.revision == "a" * 40


def test_snapshot_path_fallback_for_old_pulls():
    r = model_revision("whisper-base", {"local_dir": SNAP, "hf_repo": "Systran/faster-whisper-base"}, {})
    assert r.revision == "e" * 40
    assert [(c.role, c.repo, c.revision) for c in r.components] == [
        ("weights", "Systran/faster-whisper-base", "e" * 40)]
    assert r.artifacts_digest is None


def test_manifest_revision_fallback():
    assert model_revision("m", {}, {"revision": "d" * 40}).revision == "d" * 40


def test_unknown_revision_is_none_not_error():
    r = model_revision("mine", {"local_dir": "/data/my-weights"}, {})
    assert r.revision is None and r.artifacts_digest is None
    assert revision_headers(r) == [(b"x-muse-model", b"mine")]
    assert system_fingerprint(r) is None


def test_lora_adds_base_component_and_digest():
    catalog = {"sdxl-turbo": {"revision": "b" * 40, "hf_repo": "stabilityai/sdxl-turbo"}}
    r = model_revision(
        "pixel-art-xl",
        {"local_dir": "/w/models--nerijs--pixel-art-xl/snapshots/" + "c" * 40,
         "hf_repo": "nerijs/pixel-art-xl"},
        {"base_snapshot": {"reference": "sdxl-turbo", "repo_id": "stabilityai/sdxl-turbo", "revision": "b" * 40},
         "capabilities": {"lora_adapter": True, "base_model": "sdxl-turbo"}}, catalog)
    assert [c.role for c in r.components] == ["weights", "base"]
    assert r.components[1].revision == "b" * 40
    assert len(r.artifacts_digest) == 16
    h = dict(revision_headers(r))
    assert h[b"x-muse-model-artifacts"] == r.artifacts_digest.encode()
    assert h[b"x-muse-model-revision"] == b"c" * 40


def test_changed_base_override_does_not_claim_another_revision():
    r = model_revision("l", {"revision": "1" * 40, "hf_repo": "o/l"},
                       {"capabilities": {"lora_adapter": True, "base_model": "other"},
                        "base_snapshot": {"reference": "old", "repo_id": "o/old", "revision": "b" * 40}})
    assert all(c.role != "base" for c in r.components)


def test_provenance_items_and_code():
    r = model_revision("m", {"artifact_provenance": [
        {"repo_id": "a/b", "revision": "1" * 40}, {"repo_id": "a/c", "revision": "2" * 40}],
        "revision": "1" * 40, "code_revision": "f" * 40},
        {"hf_repo": "a/b", "capabilities": {"code_revision": "f" * 40}})
    assert [c.role for c in r.components] == ["weights", "weights", "code"]
    assert r.artifacts_digest


def test_code_revision_from_capabilities_with_code_repo():
    """Pulls store code_revision in manifest.capabilities (and on the entry);
    capabilities.code_repo names the auto_map repo that holds the code."""
    entry = {"revision": "e" * 40, "hf_repo": "nomic-ai/nomic-embed-text-v1.5"}
    manifest = {"hf_repo": "nomic-ai/nomic-embed-text-v1.5", "capabilities": {
        "trust_remote_code": True, "code_revision": "7" * 40,
        "code_repo": "nomic-ai/nomic-bert-2048"}}
    r = model_revision("nomic-embed-text-v1.5", entry, manifest)
    assert [(c.role, c.repo, c.revision) for c in r.components] == [
        ("weights", "nomic-ai/nomic-embed-text-v1.5", "e" * 40),
        ("code", "nomic-ai/nomic-bert-2048", "7" * 40)]
    assert r.artifacts_digest is not None


def test_code_revision_from_entry_defaults_to_primary_repo():
    entry = {"revision": "e" * 40, "hf_repo": "o/r", "code_revision": "7" * 40}
    r = model_revision("m", entry, {"hf_repo": "o/r"})
    assert r.components[-1] == provenance.ArtifactComponent("code", "o/r", "7" * 40)


def test_hex_fields_reject_trailing_newline():
    r = model_revision("m", {"revision": "a" * 40 + "\n"}, {})
    assert r.revision is None


def test_lora_base_pins_named_snapshot_across_catalog_updates(tmp_path):
    from dataclasses import asdict

    import pytest
    from muse.core.hf_repo import LoraBaseSnapshot, pin_lora_base
    from muse.core.resolvers import ResolverError

    repo = "org/base"
    catalog = {}
    for model_id, revision in (("base-v1", "a" * 40), ("base-v2", "b" * 40)):
        directory = tmp_path / "models--org--base" / "snapshots" / revision
        directory.mkdir(parents=True)
        catalog[model_id] = {"hf_repo": repo, "revision": revision, "local_dir": str(directory)}

    with pytest.raises(ResolverError, match="multiple snapshots"):
        pin_lora_base(repo, catalog)
    pin = pin_lora_base("base-v2", catalog)
    manifest = {"base_snapshot": asdict(pin), "capabilities": {
        "lora_adapter": True, "base_model": "base-v2"}}
    assert LoraBaseSnapshot.from_manifest(manifest).local_path(catalog) == catalog["base-v2"]["local_dir"]
    del catalog["base-v2"]
    assert pin.local_path(catalog) is None
    r = model_revision("lora", {"hf_repo": "o/lora", "revision": "1" * 40}, manifest, catalog)
    assert r.components[1] == provenance.ArtifactComponent("base", repo, "b" * 40)


def test_fingerprint_format():
    assert system_fingerprint(model_revision("q", {"revision": "0123456789abcdef" + "0" * 24}, {})) == "q@0123456789ab"


def test_lookup_unknown_never_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSE_CATALOG_DIR", str(tmp_path))
    r = lookup_revision("nope")
    assert r.model_id == "nope" and r.revision is None and r.components == ()


def test_lookup_reads_catalog(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSE_CATALOG_DIR", str(tmp_path))
    cat = tmp_path / "catalog.json"
    cat.write_text(json.dumps({"x": {"revision": "a" * 40, "hf_repo": "o/x",
                                     "manifest": {"model_id": "x", "modality": "audio/speech",
                                                  "hf_repo": "o/x"}}}))
    assert lookup_revision("x").revision == "a" * 40
    cat.write_text(json.dumps({"x": {"revision": "b" * 40, "hf_repo": "o/x",
                                     "manifest": {"model_id": "x", "modality": "audio/speech",
                                                  "hf_repo": "o/x"}}}))
    import os
    os.utime(cat, ns=(10**18, 10**18))
    assert lookup_revision("x").revision == "b" * 40


def test_lookup_revision_cache_never_stores_result_for_old_mtime(monkeypatch, tmp_path):
    """A result computed against an old mtime must not land in the new cache."""
    import threading
    from muse.core import provenance, catalog_store

    path = tmp_path / "catalog.json"
    path.write_text("{}")
    monkeypatch.setattr(catalog_store, "_catalog_path", lambda: path)
    provenance._cache.clear()
    provenance._cache_key = None

    entered = threading.Event()
    release = threading.Event()

    def slow_read():
        entered.set()
        release.wait(5)
        return {"m": {"manifest": {}}}

    monkeypatch.setattr(catalog_store, "read_catalog_snapshot", slow_read)
    t = threading.Thread(target=provenance.lookup_revision, args=("m",))
    t.start()
    assert entered.wait(5)
    # catalog changes while the slow lookup is in flight
    import os
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000))
    monkeypatch.setattr(catalog_store, "read_catalog_snapshot", lambda: {})
    provenance.lookup_revision("other")  # observes the new mtime, resets cache
    release.set()
    t.join(5)
    assert "m" not in provenance._cache


def test_lookup_revision_sees_same_size_same_mtime_replacement(tmp_path, monkeypatch):
    """An atomic replace that keeps size and mtime still invalidates the cache."""
    import os

    monkeypatch.setenv("MUSE_CATALOG_DIR", str(tmp_path))
    cat = tmp_path / "catalog.json"

    def doc(rev):
        return json.dumps({"x": {"revision": rev * 40, "hf_repo": "o/x",
                                 "manifest": {"model_id": "x", "modality": "audio/speech",
                                              "hf_repo": "o/x"}}})

    cat.write_text(doc("a"))
    os.utime(cat, ns=(10**18, 10**18))
    assert lookup_revision("x").revision == "a" * 40
    tmp = tmp_path / "catalog.json.new"
    tmp.write_text(doc("b"))
    os.utime(tmp, ns=(10**18, 10**18))
    os.replace(tmp, cat)  # same size, same mtime, new inode
    assert lookup_revision("x").revision == "b" * 40
