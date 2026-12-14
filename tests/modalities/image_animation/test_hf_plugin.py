"""Tests for the image_animation HF plugin (fused-checkpoint AnimateDiff variants)."""
from pathlib import Path
from unittest.mock import MagicMock

from muse.modalities.image_animation.hf import HF_PLUGIN
from muse.core.discovery import REQUIRED_HF_PLUGIN_KEYS
from muse.core.resolvers import ResolvedModel


def _fake_info(
    repo_id="org/repo", siblings=None, tags=None, sha="a" * 40, pipeline_class=None,
):
    info = MagicMock()
    info.id = repo_id
    info.pipeline_tag = None
    info.config = (
        {"diffusers": {"_class_name": pipeline_class}} if pipeline_class else {}
    )
    info.siblings = [MagicMock(rfilename=f) for f in (siblings or [])]
    info.tags = tags or []
    info.card_data = MagicMock(license=None)
    info.sha = sha
    return info


def test_plugin_has_all_required_keys():
    for key in REQUIRED_HF_PLUGIN_KEYS:
        assert key in HF_PLUGIN


def test_plugin_metadata_correct():
    assert HF_PLUGIN["modality"] == "image/animation"
    assert HF_PLUGIN["runtime_path"].endswith(":AnimateDiffRuntime")
    # priority 110: tag + repo-name pattern, more specific than the generic
    # text-classification catch-all (200) but less specific than file-pattern
    # plugins (100).
    assert HF_PLUGIN["priority"] == 110


def test_sniff_true_on_animatediff_pipeline_class():
    """model_index.json + text-to-video task + an AnimateDiff pipeline class."""
    info = _fake_info(
        repo_id="org/any-name",
        siblings=["model_index.json", "unet/diffusion_pytorch_model.safetensors"],
        tags=["text-to-video", "diffusers"],
        pipeline_class="AnimateDiffPipeline",
    )
    assert HF_PLUGIN["sniff"](info) is True


def test_sniff_reads_the_diffusers_class_tag():
    info = _fake_info(
        siblings=["model_index.json"],
        tags=["text-to-video", "diffusers:AnimateDiffPipeline"],
    )
    assert HF_PLUGIN["sniff"](info) is True


def test_sniff_false_without_text_to_video_tag():
    info = _fake_info(
        siblings=["model_index.json"], tags=["text-to-image"],
        pipeline_class="AnimateDiffPipeline",
    )
    assert HF_PLUGIN["sniff"](info) is False


def test_sniff_ignores_animate_or_motion_in_the_name():
    """A suggestive name without an AnimateDiff pipeline class is not claimed."""
    for repo_id in ("someorg/motion-adapter-v3", "guoyww/animatediff-motion-adapter"):
        info = _fake_info(
            repo_id=repo_id, siblings=["model_index.json"], tags=["text-to-video"],
            pipeline_class="TextToVideoSDPipeline",
        )
        assert HF_PLUGIN["sniff"](info) is False


def test_resolve_leaves_steps_and_guidance_to_runtime_or_curated():
    """No step/guidance preset from the name; AnimateLCM's 4 steps / CFG 1.0
    are written in its curated entry."""
    info = _fake_info(
        repo_id="wangfuyun/AnimateLCM",
        siblings=["model_index.json"],
        tags=["text-to-video"],
        pipeline_class="AnimateDiffPipeline",
    )
    result = HF_PLUGIN["resolve"]("wangfuyun/AnimateLCM", None, info)
    assert isinstance(result, ResolvedModel)
    caps = result.manifest["capabilities"]
    assert "default_steps" not in caps
    assert "default_guidance" not in caps
    assert "base_model" in caps
    assert caps["supports_text_to_animation"] is True
    assert caps["adapter_model_subdir"] == "motion_adapter"
    assert caps["base_model_subdir"] == "base_model"


def test_curated_animatelcm_states_its_schedule():
    from muse.core.curated import find_curated

    caps = find_curated("animatelcm").capabilities
    assert caps["default_steps"] == 4
    assert caps["default_guidance"] == 1.0


def test_download_materializes_pinned_adapter_and_base(monkeypatch, tmp_path):
    from muse.modalities.image_animation import hf as module

    calls = []

    def fake_download(**kwargs):
        calls.append(kwargs)
        target = Path(kwargs["local_dir"])
        target.mkdir(parents=True)
        if target.name == "motion_adapter":
            files = ("model_index.json", "model.safetensors")
        else:
            files = (
                "model_index.json",
                "feature_extractor/preprocessor_config.json",
                "safety_checker/config.json",
                "safety_checker/model.safetensors",
                "scheduler/scheduler_config.json",
                "text_encoder/config.json",
                "text_encoder/model.safetensors",
                "tokenizer/tokenizer_config.json",
                "unet/config.json",
                "unet/diffusion_pytorch_model.safetensors",
                "vae/config.json",
                "vae/diffusion_pytorch_model.safetensors",
            )
        for relative in files:
            path = target / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"payload")
        return str(target)

    monkeypatch.setattr(module, "snapshot_download", fake_download)
    resolved = module.HF_PLUGIN["resolve"](
        "wangfuyun/AnimateLCM",
        None,
        _fake_info(repo_id="wangfuyun/AnimateLCM", sha="c" * 40),
    )

    bundle = resolved.download(tmp_path)

    assert (bundle / "motion_adapter" / "model.safetensors").is_file()
    assert (bundle / "base_model" / "unet" / "config.json").is_file()
    assert [(call["repo_id"], call["revision"]) for call in calls] == [
        ("wangfuyun/AnimateLCM", "c" * 40),
        (
            "emilianJR/epiCRealism",
            "6522cf856b8c8e14638a0aaa7bd89b1b098aed17",
        ),
    ]
    assert "*.ckpt" not in calls[0]["allow_patterns"]
    assert "*.safetensors" in calls[0]["allow_patterns"]
    assert resolved.artifact_provenance[1]["revision"] == (
        "6522cf856b8c8e14638a0aaa7bd89b1b098aed17"
    )
    assert "unet/*.safetensors" in (
        resolved.artifact_provenance[1]["required_patterns"]
    )


def test_search_yields_results_with_modality_tag():
    """Search filters by text-to-video and yields image/animation rows."""
    fake_api = MagicMock()
    fake_repo = MagicMock(
        id="org/animatediff-thing", downloads=42,
        tags=["text-to-video", "diffusers:AnimateDiffPipeline"], config=None,
    )
    other = MagicMock(
        id="org/animatediff-named-but-not", downloads=9,
        tags=["text-to-video", "diffusers:TextToVideoSDPipeline"], config=None,
    )
    fake_api.list_models.return_value = [fake_repo, other]
    rows = list(HF_PLUGIN["search"](fake_api, "animate", sort="downloads", limit=20))
    assert len(rows) == 1
    assert rows[0].modality == "image/animation"
    # Confirm the search filter targets text-to-video
    fake_api.list_models.assert_called_once()
    call_kwargs = fake_api.list_models.call_args.kwargs
    assert call_kwargs["filter"] == "text-to-video"
