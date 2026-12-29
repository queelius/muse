"""Supply-chain invariants for code executed from Hugging Face repos."""
from __future__ import annotations

import re
from pathlib import Path

import muse.models
from muse.core.curated import load_curated
from muse.core.discovery import discover_models


_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


def test_bundled_remote_code_models_have_reviewed_commit_pins():
    models_dir = Path(muse.models.__file__).parent
    discovered = discover_models([models_dir])
    remote_code = {
        model_id: item.manifest
        for model_id, item in discovered.items()
        if (item.manifest.get("capabilities") or {}).get("trust_remote_code")
    }

    assert set(remote_code) == {"mert-v1-95m", "nv-embed-v2", "birefnet-lite"}
    for model_id, manifest in remote_code.items():
        assert _COMMIT_RE.fullmatch(manifest.get("revision", "")), model_id


def test_curated_remote_code_models_have_reviewed_commit_pins():
    remote_code = {
        entry.id: entry
        for entry in load_curated()
        if entry.capabilities.get("trust_remote_code")
    }

    assert set(remote_code) == {
        "nomic-embed-text-v1.5",
        "jina-reranker-v2-base-multilingual",
        "birefnet",
    }
    for model_id, entry in remote_code.items():
        assert _COMMIT_RE.fullmatch(entry.revision or ""), model_id
        if entry.code_revision is not None:
            assert _COMMIT_RE.fullmatch(entry.code_revision), model_id


def test_sdk_backed_3d_entries_do_not_claim_transformers_remote_code():
    entries = {entry.id: entry for entry in load_curated()}
    for model_id in ("trellis-image", "hunyuan3d-2"):
        assert not entries[model_id].capabilities.get("trust_remote_code")


def test_curated_code_revision_entries_name_their_code_repo():
    """Provenance labels the pinned code component with capabilities.code_repo."""
    entries = {entry.id: entry for entry in load_curated()}
    assert entries["nomic-embed-text-v1.5"].capabilities.get("code_repo") == (
        "nomic-ai/nomic-bert-2048")


def test_external_auto_map_requires_same_reviewed_repository_and_revision(tmp_path):
    import json
    import pytest
    from muse.core.remote_code import validate_snapshot_code
    from muse.core.resolvers import ResolverError

    config = {"auto_map": {"AutoTokenizer": [None, "reviewed/code--tokenizer.Tokenizer"]}}
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(config))
    approved = {"trust_remote_code": True, "code_repo": "reviewed/code", "code_revision": "a" * 40}
    validate_snapshot_code(tmp_path, approved)
    for change in ({"code_repo": "other/code"}, {"code_revision": None}):
        with pytest.raises(ResolverError, match="no reviewed pin"):
            validate_snapshot_code(tmp_path, {**approved, **change})
