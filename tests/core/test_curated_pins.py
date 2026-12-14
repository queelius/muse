"""Every shipped Hugging Face source is pinned to a full commit.

The owner's rule: curated entries and bundled scripts install one immutable
commit each. Following a branch is the caller's per-pull `--revision`.
"""
from __future__ import annotations

import importlib
import pkgutil
import re
from importlib.resources import files

import pytest
import yaml

from muse.core.curated import _entry_from_dict

FULL_COMMIT = re.compile(r"[0-9a-f]{40}")


def _raw_curated() -> list[dict]:
    return yaml.safe_load(files("muse").joinpath("curated.yaml").read_text())


def _bundled_manifests() -> list[tuple[str, dict]]:
    import muse.models as models_pkg

    out = []
    for info in pkgutil.iter_modules(models_pkg.__path__):
        if info.name.startswith("_"):
            continue
        module = importlib.import_module(f"muse.models.{info.name}")
        out.append((info.name, module.MANIFEST))
    return out


def test_every_curated_uri_entry_pins_a_full_commit():
    missing = [
        e["id"] for e in _raw_curated()
        if e.get("uri") and not FULL_COMMIT.fullmatch(str(e.get("revision", "")))
    ]
    assert missing == [], f"curated URI entries without a full commit: {missing}"


def test_every_curated_code_repo_is_pinned():
    for e in _raw_curated():
        if (e.get("capabilities") or {}).get("code_repo"):
            assert FULL_COMMIT.fullmatch(str(e.get("code_revision", ""))), e["id"]


def test_shipped_curated_file_loads_every_entry():
    """No entry is dropped by validation (a dropped entry logs and vanishes)."""
    from muse.core.curated import _reset_curated_cache_for_tests, load_curated

    _reset_curated_cache_for_tests()
    try:
        assert [e.id for e in load_curated()] == [e["id"] for e in _raw_curated()]
    finally:
        _reset_curated_cache_for_tests()


def test_every_bundled_script_with_weights_pins_a_full_commit():
    bad = []
    for name, manifest in _bundled_manifests():
        if manifest.get("weights") == "none":
            assert not manifest.get("hf_repo"), name
            continue
        if not manifest.get("hf_repo"):
            bad.append((name, "no hf_repo"))
        elif not FULL_COMMIT.fullmatch(str(manifest.get("revision", ""))):
            bad.append((name, "revision"))
        for artifact in manifest.get("hf_artifacts") or ():
            if not FULL_COMMIT.fullmatch(str(artifact.get("revision", ""))):
                bad.append((name, artifact.get("repo_id")))
    assert bad == [], f"bundled scripts with unpinned repos: {bad}"


def test_loader_refuses_a_uri_entry_without_a_revision_naming_it():
    with pytest.raises(ValueError, match=r"'some-model'.*revision"):
        _entry_from_dict({"id": "some-model", "uri": "hf://org/repo"})


def test_loader_refuses_a_short_revision():
    with pytest.raises(ValueError, match="'some-model'"):
        _entry_from_dict({"id": "some-model", "uri": "hf://org/repo", "revision": "main"})


def test_loader_skips_the_unpinned_entry_and_logs_its_id(tmp_path, monkeypatch, caplog):
    from muse.core import curated

    path = tmp_path / "curated.yaml"
    path.write_text(
        "- id: pinned\n  uri: hf://org/a\n  revision: " + "a" * 40 + "\n"
        "- id: unpinned\n  uri: hf://org/b\n"
        "- id: kokoro-82m\n  bundled: true\n"
    )
    monkeypatch.setattr(curated, "_curated_yaml_path", lambda: path)
    curated._reset_curated_cache_for_tests()
    try:
        with caplog.at_level("ERROR", logger="muse.core.curated"):
            ids = [e.id for e in curated.load_curated()]
    finally:
        curated._reset_curated_cache_for_tests()
    assert ids == ["pinned", "kokoro-82m"]
    assert "'unpinned'" in caplog.text


def test_bundled_entries_need_no_revision():
    entry = _entry_from_dict({"id": "kokoro-82m", "bundled": True})
    assert entry.revision is None
