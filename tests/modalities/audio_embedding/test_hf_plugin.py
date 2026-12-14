"""Tests for the audio/embedding HF resolver plugin."""
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from muse.modalities.audio_embedding.hf import HF_PLUGIN


_FAKE_REVISION = "1" * 40


def _fake_info(
    repo_id, tags=(), siblings=(), card=None, sha=_FAKE_REVISION, model_type=None,
):
    return SimpleNamespace(
        id=repo_id,
        tags=list(tags),
        siblings=[SimpleNamespace(rfilename=s) for s in siblings],
        card_data=card,
        sha=sha,
        config={"model_type": model_type} if model_type else None,
    )


def test_plugin_keys_present():
    keys = {"modality", "runtime_path", "pip_extras", "system_packages",
            "priority", "sniff", "resolve", "search"}
    assert keys.issubset(HF_PLUGIN.keys())


def test_plugin_modality_and_priority():
    assert HF_PLUGIN["modality"] == "audio/embedding"
    # 105: between embedding/text (110) and image-generation file-pattern (100).
    assert HF_PLUGIN["priority"] == 105


def test_plugin_runtime_path():
    assert HF_PLUGIN["runtime_path"] == (
        "muse.modalities.audio_embedding.runtimes.transformers_audio"
        ":AudioEmbeddingRuntime"
    )


def test_plugin_pip_extras_includes_torch_transformers_librosa():
    extras = HF_PLUGIN["pip_extras"]
    assert any("torch" in e for e in extras)
    assert any("transformers" in e for e in extras)
    assert any("librosa" in e for e in extras)


@pytest.mark.parametrize("model_type", ["clap", "wav2vec2", "hubert", "wavlm"])
def test_sniff_true_for_audio_model_type_with_feature_extraction(model_type):
    info = _fake_info(
        "org/any-name", tags=["feature-extraction"], model_type=model_type,
    )
    assert HF_PLUGIN["sniff"](info) is True


@pytest.mark.parametrize("repo_id", [
    "laion/clap-htsat-fused", "m-a-p/MERT-v1-95M", "acme/audio-encoder-v1",
])
def test_sniff_ignores_audio_names_without_an_audio_model_type(repo_id):
    info = _fake_info(repo_id, tags=["feature-extraction"])
    assert HF_PLUGIN["sniff"](info) is False


def test_sniff_false_when_tag_missing():
    """No feature-extraction tag means we skip even with a matching name."""
    info = _fake_info(
        "laion/clap-htsat-fused",
        tags=["audio-classification"],
        siblings=["preprocessor_config.json"],
        model_type="clap",
    )
    assert HF_PLUGIN["sniff"](info) is False


def test_sniff_false_for_a_text_model_type():
    """Tag present but the config is not an audio architecture."""
    info = _fake_info(
        "sentence-transformers/all-MiniLM-L6-v2",
        tags=["feature-extraction"],
        siblings=["model.safetensors"],
    )
    assert HF_PLUGIN["sniff"](info) is False


def test_sniff_false_for_chat_completion_repo():
    info = _fake_info("Qwen/Qwen3-8B-GGUF",
                     tags=["chat", "text-generation"],
                     siblings=["model.gguf"])
    assert HF_PLUGIN["sniff"](info) is False


def test_sniff_false_for_no_tags_attribute():
    """Defensive: tags attribute missing entirely."""
    info = SimpleNamespace(
        id="laion/clap-htsat-fused",
        siblings=[SimpleNamespace(rfilename="preprocessor_config.json")],
        card_data=None,
    )
    assert HF_PLUGIN["sniff"](info) is False


def test_resolve_synthesizes_manifest_for_clap():
    info = _fake_info(
        "laion/clap-htsat-fused", tags=["feature-extraction"],
        siblings=["preprocessor_config.json"], model_type="clap",
        card=SimpleNamespace(license="apache-2.0"),
    )
    m = HF_PLUGIN["resolve"]("laion/clap-htsat-fused", None, info).manifest
    assert m["model_id"] == "clap-htsat-fused"
    assert m["modality"] == "audio/embedding"
    assert m["license"] == "apache-2.0"
    caps = m["capabilities"]
    assert caps["supports_text_embeddings_too"] is True
    # Width and sample rate are read from the model at load, never the name.
    assert "dimensions" not in caps
    assert "sample_rate" not in caps


def test_resolve_wav2vec_is_audio_only():
    info = _fake_info(
        "facebook/wav2vec2-base", tags=["feature-extraction"], model_type="wav2vec2",
    )
    caps = HF_PLUGIN["resolve"]("facebook/wav2vec2-base", None, info).manifest["capabilities"]
    assert caps["supports_text_embeddings_too"] is False
    assert "dimensions" not in caps


def test_resolve_never_sets_trust_remote_code():
    """Remote code is authorized only by a curated entry (MERT)."""
    info = _fake_info("m-a-p/MERT-v1-95M", tags=["feature-extraction"])
    caps = HF_PLUGIN["resolve"]("m-a-p/MERT-v1-95M", None, info).manifest["capabilities"]
    assert "trust_remote_code" not in caps


def test_mert_download_uses_resolved_commit(tmp_path, monkeypatch):
    import muse.modalities.audio_embedding.hf as plugin_module

    calls = {}
    monkeypatch.setattr(
        plugin_module,
        "snapshot_download",
        lambda **kwargs: calls.update(kwargs) or str(tmp_path / "snapshot"),
    )
    resolved = HF_PLUGIN["resolve"](
        "m-a-p/MERT-v1-95M",
        None,
        _fake_info("m-a-p/MERT-v1-95M", tags=["feature-extraction"]),
    )
    resolved.download(tmp_path)
    assert calls["revision"] == _FAKE_REVISION


def test_resolve_wav2vec_repo_does_not_set_trust_remote_code():
    """Security-conservative: only the MERT family gets
    trust_remote_code=True. Every other family (wav2vec here) must NOT
    carry the flag at all (absent, not even False)."""
    info = _fake_info(
        "facebook/wav2vec2-base-960h",
        tags=["feature-extraction"],
        siblings=["preprocessor_config.json"],
    )
    resolved = HF_PLUGIN["resolve"]("facebook/wav2vec2-base-960h", None, info)
    caps = resolved.manifest["capabilities"]
    assert "trust_remote_code" not in caps


def test_resolve_backend_path_points_to_runtime():
    info = _fake_info(
        "laion/clap-htsat-fused",
        tags=["feature-extraction"],
        siblings=["preprocessor_config.json"],
    )
    resolved = HF_PLUGIN["resolve"]("laion/clap-htsat-fused", None, info)
    assert resolved.backend_path == HF_PLUGIN["runtime_path"]


def test_resolve_includes_pip_extras_in_manifest():
    info = _fake_info(
        "laion/clap-htsat-fused",
        tags=["feature-extraction"],
        siblings=["preprocessor_config.json"],
    )
    resolved = HF_PLUGIN["resolve"]("laion/clap-htsat-fused", None, info)
    extras = resolved.manifest["pip_extras"]
    assert any("torch" in e for e in extras)
    assert any("transformers" in e for e in extras)
    assert any("librosa" in e for e in extras)


def test_resolve_when_card_data_missing_license_is_none():
    info = _fake_info(
        "laion/clap-htsat-fused",
        tags=["feature-extraction"],
        siblings=["preprocessor_config.json"],
        card=None,
    )
    resolved = HF_PLUGIN["resolve"]("laion/clap-htsat-fused", None, info)
    assert resolved.manifest["license"] is None


def test_search_keeps_repos_tagged_with_an_audio_model_type():
    api = MagicMock()
    api.list_models.return_value = [
        SimpleNamespace(id="laion/clap-htsat-fused", downloads=2_000, tags=["clap"]),
        SimpleNamespace(id="org/audio-embedder", downloads=900, tags=["bert"]),
        SimpleNamespace(id="facebook/wav2vec2-base", downloads=500, tags=["wav2vec2"]),
    ]
    out = list(HF_PLUGIN["search"](api, "audio", sort="downloads", limit=10))
    assert [r.model_id for r in out] == ["clap-htsat-fused", "wav2vec2-base"]
    assert all(r.modality == "audio/embedding" for r in out)


def test_search_calls_list_models_with_feature_extraction_filter():
    api = MagicMock()
    api.list_models.return_value = []
    list(HF_PLUGIN["search"](api, "x", sort="downloads", limit=5))
    _, kwargs = api.list_models.call_args
    assert kwargs["filter"] == "feature-extraction"
    assert kwargs["sort"] == "downloads"
    assert kwargs["limit"] == 5
    assert kwargs["search"] == "x"


def test_resolve_capabilities_include_memory_gb():
    """Every resolved manifest should declare memory_gb (used by
    `muse models list` for budgeting)."""
    info = _fake_info(
        "laion/clap-htsat-fused",
        tags=["feature-extraction"],
        siblings=["preprocessor_config.json"],
    )
    resolved = HF_PLUGIN["resolve"]("laion/clap-htsat-fused", None, info)
    assert "memory_gb" in resolved.manifest["capabilities"]


def test_resolve_capabilities_include_device_auto():
    info = _fake_info(
        "laion/clap-htsat-fused",
        tags=["feature-extraction"],
        siblings=["preprocessor_config.json"],
    )
    resolved = HF_PLUGIN["resolve"]("laion/clap-htsat-fused", None, info)
    assert resolved.manifest["capabilities"]["device"] == "auto"


def test_resolve_capabilities_include_max_duration_seconds():
    info = _fake_info(
        "laion/clap-htsat-fused",
        tags=["feature-extraction"],
        siblings=["preprocessor_config.json"],
    )
    resolved = HF_PLUGIN["resolve"]("laion/clap-htsat-fused", None, info)
    assert "max_duration_seconds" in resolved.manifest["capabilities"]
