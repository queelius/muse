"""Tests for the video_generation HF plugin (text-to-video repos).

The runtime and capability defaults follow the diffusers pipeline class
(model_index.json `_class_name`); the repo name is never consulted.
"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from muse.core.discovery import REQUIRED_HF_PLUGIN_KEYS
from muse.core.resolvers import ResolvedModel, ResolverError
from muse.modalities.video_generation.hf import HF_PLUGIN


def _fake_info(
    repo_id="org/repo", siblings=None, tags=None, license=None, pipeline_class=None,
):
    info = MagicMock()
    info.id = repo_id
    info.siblings = [MagicMock(rfilename=f) for f in (siblings or [])]
    info.tags = tags or []
    info.pipeline_tag = None
    info.config = (
        {"diffusers": {"_class_name": pipeline_class}} if pipeline_class else None
    )
    info.card_data = MagicMock(license=license)
    return info


def test_plugin_has_all_required_keys():
    for key in REQUIRED_HF_PLUGIN_KEYS:
        assert key in HF_PLUGIN


def test_plugin_metadata_correct():
    assert HF_PLUGIN["modality"] == "video/generation"
    assert HF_PLUGIN["runtime_path"].endswith(":WanRuntime")
    assert HF_PLUGIN["priority"] == 105


@pytest.mark.parametrize("pipeline_class", [
    "WanPipeline", "CogVideoXPipeline", "LTXPipeline", "MochiPipeline",
    "HunyuanVideoPipeline",
])
def test_sniff_true_for_a_known_pipeline_class(pipeline_class):
    info = _fake_info(
        repo_id="org/any-name", tags=["text-to-video", "diffusers"],
        pipeline_class=pipeline_class,
    )
    assert HF_PLUGIN["sniff"](info) is True


def test_sniff_reads_the_diffusers_class_tag():
    info = _fake_info(tags=["text-to-video", "diffusers:CogVideoXPipeline"])
    assert HF_PLUGIN["sniff"](info) is True


def test_sniff_false_without_text_to_video_tag():
    info = _fake_info(tags=["text-to-image"], pipeline_class="WanPipeline")
    assert HF_PLUGIN["sniff"](info) is False


def test_sniff_false_for_unrelated_repo():
    info = _fake_info(
        repo_id="stabilityai/stable-diffusion-2-1", tags=["text-to-image"],
        pipeline_class="StableDiffusionPipeline",
    )
    assert HF_PLUGIN["sniff"](info) is False


def test_sniff_false_for_text_to_video_without_known_class():
    info = _fake_info(
        repo_id="someorg/random-video-model", tags=["text-to-video"],
        pipeline_class="TextToVideoSDPipeline",
    )
    assert HF_PLUGIN["sniff"](info) is False


@pytest.mark.parametrize("repo_id", [
    "Wan-AI/Wan2.1-T2V-1.3B", "THUDM/CogVideoX-2b", "Lightricks/LTX-Video",
    "genmo/mochi-1-preview", "tencent/HunyuanVideo", "someone/my-wan-finetune",
])
def test_sniff_ignores_family_names_without_the_class(repo_id):
    info = _fake_info(repo_id=repo_id, tags=["text-to-video"])
    assert HF_PLUGIN["sniff"](info) is False


def test_resolve_wan_dispatches_to_wan_runtime():
    info = _fake_info(
        repo_id="Wan-AI/Wan2.1-T2V-1.3B", tags=["text-to-video"],
        license="apache-2.0", pipeline_class="WanPipeline",
    )
    result = HF_PLUGIN["resolve"]("Wan-AI/Wan2.1-T2V-1.3B", None, info)
    assert isinstance(result, ResolvedModel)
    assert result.backend_path.endswith(":WanRuntime")
    caps = result.manifest["capabilities"]
    assert caps["device"] == "cuda"
    assert caps["default_duration_seconds"] == 5.0
    assert caps["default_fps"] == 5
    assert caps["memory_gb"] == 6.0
    assert result.manifest["modality"] == "video/generation"
    assert result.manifest["license"] == "apache-2.0"
    assert result.manifest["model_id"] == "wan2.1-t2v-1.3b"
    assert "diffusers>=0.32" in "\n".join(result.manifest["pip_extras"])


@pytest.mark.parametrize("pipeline_class,runtime,expected", [
    ("CogVideoXPipeline", ":CogVideoXRuntime",
     {"default_duration_seconds": 6.0, "default_fps": 8, "memory_gb": 9.0}),
    ("LTXPipeline", ":WanRuntime",
     {"default_fps": 30, "default_size": [1216, 704], "memory_gb": 16.0}),
    ("MochiPipeline", ":WanRuntime",
     {"default_size": [848, 480], "memory_gb": 24.0}),
    ("HunyuanVideoPipeline", ":WanRuntime",
     {"default_size": [1280, 720], "memory_gb": 60.0}),
])
def test_resolve_dispatches_by_pipeline_class(pipeline_class, runtime, expected):
    info = _fake_info(
        repo_id="org/any-name", tags=["text-to-video"], pipeline_class=pipeline_class,
    )
    result = HF_PLUGIN["resolve"]("org/any-name", None, info)
    assert result.backend_path.endswith(runtime)
    caps = result.manifest["capabilities"]
    for key, value in expected.items():
        assert caps[key] == value, key


def test_resolve_capabilities_are_fresh_copies():
    info = _fake_info(tags=["text-to-video"], pipeline_class="WanPipeline")
    a = HF_PLUGIN["resolve"]("org/a", None, info)
    a.manifest["capabilities"]["default_size"][0] = 1
    b = HF_PLUGIN["resolve"]("org/b", None, info)
    assert b.manifest["capabilities"]["default_size"] == [832, 480]


def test_resolve_refuses_an_unknown_pipeline_class():
    """An explicit --modality video/generation still needs a known class."""
    info = _fake_info(tags=["text-to-video"], pipeline_class="TextToVideoSDPipeline")
    with pytest.raises(ResolverError, match="pipeline class"):
        HF_PLUGIN["resolve"]("org/x", None, info)


def test_search_keeps_only_known_pipeline_classes():
    fake_api = MagicMock()
    fake_api.list_models.return_value = [
        MagicMock(id="Wan-AI/Wan2.1-T2V-14B", downloads=1234,
                  tags=["diffusers:WanPipeline"], config=None),
        MagicMock(id="someone/wan-lookalike", downloads=99,
                  tags=["diffusers:TextToVideoSDPipeline"], config=None),
    ]
    rows = list(
        HF_PLUGIN["search"](fake_api, "wan", sort="downloads", limit=20)
    )
    assert [r.uri for r in rows] == ["hf://Wan-AI/Wan2.1-T2V-14B"]
    assert rows[0].modality == "video/generation"
    call_kwargs = fake_api.list_models.call_args.kwargs
    assert call_kwargs["filter"] == "text-to-video"


def test_animation_plugin_wins_animatediff_repos():
    """An AnimateDiff pipeline belongs to image/animation, never here."""
    from muse.modalities.image_animation.hf import HF_PLUGIN as ANIM

    info = _fake_info(
        repo_id="wangfuyun/AnimateLCM",
        siblings=["model_index.json"],
        tags=["text-to-video", "diffusers"],
        pipeline_class="AnimateDiffPipeline",
    )
    assert ANIM["sniff"](info) is True
    assert HF_PLUGIN["sniff"](info) is False
