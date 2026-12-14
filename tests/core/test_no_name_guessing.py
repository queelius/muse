"""Muse decides from repo metadata, never from repository names.

Covers the explicit `--modality` path, the "cannot decide, pass
--modality" failure, the metadata each plugin now reads instead of a name,
and the curated entries that state formerly name-inferred values.
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from muse.core.resolvers import ResolverError

_SHA = "a" * 40


@pytest.fixture(autouse=True)
def repo_files(tmp_path, monkeypatch):
    """Repo JSON files served to `read_repo_json`; nothing reaches the Hub."""
    import json

    import huggingface_hub
    from huggingface_hub.errors import EntryNotFoundError

    files: dict[str, dict] = {}

    def fake_hf_hub_download(repo_id, filename, **_kwargs):
        if filename not in files:
            raise EntryNotFoundError(f"{repo_id}/{filename}")
        path = tmp_path / filename
        path.write_text(json.dumps(files[filename]))
        return str(path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_hf_hub_download)
    return files


def _info(repo_id, *, tags=(), pipeline_tag=None, files=(), config=None):
    return SimpleNamespace(
        id=repo_id,
        sha=_SHA,
        tags=list(tags),
        pipeline_tag=pipeline_tag,
        siblings=[SimpleNamespace(rfilename=f, size=1) for f in files],
        config=config,
        card_data=SimpleNamespace(license="mit"),
    )


def _resolve(uri, info, *, modality=None):
    from muse.core.resolvers_hf import HFResolver

    resolver = HFResolver()
    with patch.object(resolver._api, "repo_info", return_value=info):
        return resolver.resolve(uri, modality=modality)


# ---------------------------------------------------------------- dispatch

@pytest.mark.parametrize("repo_id", [
    "Helsinki-NLP/opus-mt-en-de",
    "stabilityai/sdxl-turbo",
    "facebook/wav2vec2-base",
    "someone/zero-shot-nli-classifier",
    "ZhengPeng7/BiRefNet",
])
def test_a_suggestive_name_alone_does_not_decide(repo_id):
    info = _info(repo_id, files=("config.json", "model.safetensors"))
    with pytest.raises(ResolverError) as exc:
        _resolve(f"hf://{repo_id}", info)
    msg = str(exc.value)
    assert "Pass --modality" in msg
    assert "does not guess from repository names" in msg
    assert "text/translation" in msg and "image/generation" in msg


def test_explicit_modality_skips_the_sniff():
    info = _info(
        "org/t5-translator", files=("config.json", "model.safetensors"),
        config={"model_type": "t5"},
    )
    resolved = _resolve("hf://org/t5-translator", info, modality="text/translation")
    assert resolved.manifest["modality"] == "text/translation"


def test_explicit_modality_still_refuses_an_unservable_repo():
    info = _info("org/clip", tags=["text-to-video"], files=("model_index.json",))
    with pytest.raises(ResolverError, match="pipeline class"):
        _resolve("hf://org/clip", info, modality="video/generation")


# ------------------------------------------------------------ pull options

def test_validate_pull_modality():
    from muse.core.catalog_pull import PullOptionError, validate_pull_modality

    validate_pull_modality("text/translation")
    with pytest.raises(PullOptionError) as exc:
        validate_pull_modality("audio/nope")
    assert "audio/nope" in str(exc.value)
    assert "chat/completion" in str(exc.value)


def test_pull_rejects_modality_for_a_bare_id():
    from muse.core.catalog_pull import PullOptionError, pull

    with pytest.raises(PullOptionError, match="resolver URIs"):
        pull("kokoro-82m", modality="audio/speech")


def test_pull_threads_modality_to_the_resolver(tmp_path, monkeypatch):
    import muse.core.catalog_pull as cp

    monkeypatch.setenv("MUSE_CATALOG_DIR", str(tmp_path))
    seen = {}

    def fake_pull_via_resolver(uri, **kwargs):
        seen["uri"] = uri
        seen.update(kwargs)
        return "t5-translator"

    monkeypatch.setattr(cp, "_pull_via_resolver", fake_pull_via_resolver)
    monkeypatch.setattr(cp, "_run_automatic_storage_maintenance", lambda: None)
    cp.pull("hf://org/t5-translator", modality="text/translation")
    assert seen["uri"] == "hf://org/t5-translator"
    assert seen["modality_override"] == "text/translation"


def test_curated_entry_and_contradicting_modality(tmp_path, monkeypatch):
    import muse.core.catalog_pull as cp
    from muse.core.curated import load_curated

    monkeypatch.setenv("MUSE_CATALOG_DIR", str(tmp_path))
    monkeypatch.setattr(cp, "_run_automatic_storage_maintenance", lambda: None)
    entry = next(e for e in load_curated() if e.id == "sdxl-turbo")
    with pytest.raises(cp.PullOptionError, match="image/generation"):
        cp.pull(entry.uri, modality="audio/speech")


def test_cli_pull_modality_errors_exit_2(capsys):
    from muse.cli_impl.pull_cmd import run_pull

    common = dict(no_probe=True, verbose=False, base=None, model_id=None)
    assert run_pull("kokoro-82m", modality="audio/speech", **common) == 2
    assert run_pull("hf://org/x", modality="audio/nope", **common) == 2
    err = capsys.readouterr().err
    assert "resolver URIs" in err
    assert "audio/nope" in err


# ------------------------------------------------- metadata, not the name

def test_translation_pair_comes_from_the_tokenizer_config(repo_files):
    repo_files["tokenizer_config.json"] = {"source_lang": "en", "target_lang": "de"}
    info = _info(
        "org/any-marian", files=("config.json", "source.spm"),
        config={"model_type": "marian"},
    )
    caps = _resolve("hf://org/any-marian", info).manifest["capabilities"]
    assert caps["source_language"] == "en"
    assert caps["target_language"] == "de"


def test_translation_without_a_declared_pair_states_none(repo_files):
    repo_files["tokenizer_config.json"] = {}
    info = _info(
        "org/opus-mt-xx-yy", files=("config.json",), config={"model_type": "marian"},
    )
    caps = _resolve("hf://org/opus-mt-xx-yy", info).manifest["capabilities"]
    assert "source_language" not in caps and "target_language" not in caps


@pytest.mark.parametrize("distilled,steps,guided", [(True, 4, False), (False, 28, True)])
def test_klein_presets_follow_is_distilled(repo_files, distilled, steps, guided):
    repo_files["model_index.json"] = {
        "_class_name": "Flux2KleinPipeline", "is_distilled": distilled,
    }
    info = _info(
        "org/any-name", tags=["text-to-image"], files=("model_index.json",),
        config={"diffusers": {"_class_name": "Flux2KleinPipeline"}},
    )
    resolved = _resolve("hf://org/any-name", info)
    caps = resolved.manifest["capabilities"]
    assert resolved.backend_path.endswith("reference:DiffusersReferenceModel")
    assert caps["default_steps"] == steps
    assert caps["supports_guidance"] is guided


def test_a_turbo_name_gets_no_invented_presets():
    info = _info(
        "org/sdxl-turbo-copy", tags=["text-to-image"], files=("model_index.json",),
        config={"diffusers": {"_class_name": "StableDiffusionXLPipeline"}},
    )
    caps = _resolve("hf://org/sdxl-turbo-copy", info).manifest["capabilities"]
    for key in ("default_steps", "default_guidance", "default_size"):
        assert key not in caps


def test_pipeline_class_is_also_read_from_the_diffusers_tag():
    from muse.core.hf_plugin_helpers import diffusers_pipeline_class

    info = _info("org/x", tags=["diffusers:CogVideoXPipeline"])
    assert diffusers_pipeline_class(info) == "CogVideoXPipeline"


def test_video_runtime_follows_the_pipeline_class():
    info = _info(
        "org/whatever", tags=["text-to-video"], files=("model_index.json",),
        config={"diffusers": {"_class_name": "CogVideoXPipeline"}},
    )
    resolved = _resolve("hf://org/whatever", info)
    assert resolved.backend_path.endswith("CogVideoXRuntime")
    assert resolved.manifest["capabilities"]["default_steps"] == 50


def test_matting_is_claimed_by_architecture():
    info = _info(
        "org/bg-remover", tags=["image-segmentation"],
        files=("config.json", "model.safetensors"),
        config={"architectures": ["BiRefNet"]},
    )
    assert _resolve("hf://org/bg-remover", info).manifest["modality"] == "image/matting"


def test_metric_depth_comes_from_the_config():
    info = _info(
        "org/depth", pipeline_tag="depth-estimation",
        files=("config.json",), config={"model_type": "zoedepth"},
    )
    caps = _resolve("hf://org/depth", info).manifest["capabilities"]
    assert caps["metric_depth"] is True


def test_zero_shot_needs_the_task_not_an_nli_name():
    info = _info(
        "org/roberta-large-mnli", pipeline_tag="text-classification",
        files=("config.json",),
    )
    caps = _resolve("hf://org/roberta-large-mnli", info).manifest["capabilities"]
    assert caps.get("supports_zero_shot") is not True


# ------------------------------------------------ curated explicit values

@pytest.mark.parametrize("model_id,expected", [
    ("sdxl-turbo", {"default_size": [512, 512], "default_steps": 1, "default_guidance": 0.0}),
    ("flux-schnell", {"default_size": [1024, 1024], "default_steps": 4, "default_guidance": 0.0}),
    ("animatelcm", {"default_steps": 4, "default_guidance": 1.0}),
    ("distilbart-cnn-12-6", {"supports_dialog_summarization": False}),
    ("dinov2-base", {"supports_text_embeddings_too": False}),
    ("flux2-klein-4b", {"default_steps": 4, "supports_guidance": False}),
    ("flux2-klein-base-4b", {"default_steps": 28, "default_guidance": 4.0}),
    ("klein-pixel-walk", {"default_steps": 28, "supports_guidance": True}),
    ("cogvideox-2b", {"default_steps": 50, "supports_image_to_video": False}),
])
def test_curated_entries_state_formerly_inferred_values(model_id, expected):
    from muse.core.curated import load_curated

    entry = next(e for e in load_curated() if e.id == model_id)
    for key, value in expected.items():
        assert entry.capabilities[key] == value, key


def test_tests_cannot_reach_a_remote_host():
    import socket

    from tests.conftest import NetworkBlockedError

    with pytest.raises(NetworkBlockedError):
        socket.create_connection(("192.0.2.1", 443), timeout=0.1)


def test_tests_cannot_resolve_a_remote_name():
    import socket

    with pytest.raises(socket.gaierror):
        socket.getaddrinfo("huggingface.co", 443)
