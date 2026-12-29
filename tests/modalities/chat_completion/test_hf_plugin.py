"""Tests for the chat_completion HF plugin (GGUF)."""
from unittest.mock import MagicMock, patch

import pytest

from muse.modalities.chat_completion.hf import HF_PLUGIN
from muse.core.discovery import REQUIRED_HF_PLUGIN_KEYS
from muse.core.resolvers import ResolvedModel


def _fake_info(siblings=None, tags=None):
    info = MagicMock()
    info.siblings = [MagicMock(rfilename=f) for f in (siblings or [])]
    info.tags = tags or []
    info.card_data = MagicMock(license=None)
    return info


def test_plugin_has_all_required_keys():
    for key in REQUIRED_HF_PLUGIN_KEYS:
        assert key in HF_PLUGIN, f"missing {key!r}"


def test_plugin_metadata_correct():
    assert HF_PLUGIN["modality"] == "chat/completion"
    assert HF_PLUGIN["runtime_path"] == (
        "muse.modalities.chat_completion.runtimes.llama_server:LlamaServerModel"
    )
    assert HF_PLUGIN["priority"] == 100


def test_sniff_true_on_repo_with_gguf_files():
    info = _fake_info(siblings=["model-q4_k_m.gguf"])
    assert HF_PLUGIN["sniff"](info) is True


def test_sniff_false_when_no_gguf():
    info = _fake_info(siblings=["model.bin", "config.json"])
    assert HF_PLUGIN["sniff"](info) is False


def test_resolve_requires_variant_for_gguf():
    info = _fake_info(siblings=["model-q4_k_m.gguf", "model-q8_0.gguf"])
    from muse.core.resolvers import ResolverError
    with pytest.raises(ResolverError, match="variant required"):
        HF_PLUGIN["resolve"]("org/Model-GGUF", None, info)


def test_resolve_returns_resolved_model_with_correct_manifest():
    info = _fake_info(siblings=["model-q4_k_m.gguf"])
    with patch("muse.modalities.chat_completion.hf._try_sniff_tools_from_repo", return_value=False), \
         patch("muse.modalities.chat_completion.hf._try_sniff_context_length_from_repo", return_value=None):
        result = HF_PLUGIN["resolve"]("org/Model-GGUF", "q4_k_m", info)
    assert isinstance(result, ResolvedModel)
    assert result.manifest["modality"] == "chat/completion"
    assert result.manifest["hf_repo"] == "org/Model-GGUF"
    assert result.manifest["capabilities"]["gguf_file"] == "model-q4_k_m.gguf"
    assert result.backend_path.endswith(":LlamaServerModel")


def test_resolve_names_only_the_variant_files_for_seeding():
    info = _fake_info(siblings=["model-q4_k_m.gguf", "model-q8_0.gguf", "model-f16.gguf"])
    with patch("muse.modalities.chat_completion.hf._try_sniff_tools_from_repo", return_value=False), \
         patch("muse.modalities.chat_completion.hf._try_sniff_context_length_from_repo", return_value=None):
        result = HF_PLUGIN["resolve"]("org/Model-GGUF", "q4_k_m", info)
    assert "model-q4_k_m.gguf" in result.allow_patterns
    assert not {"model-q8_0.gguf", "model-f16.gguf"} & set(result.allow_patterns)


def _resolve(siblings, variant, *, tools=False, ctx=None, repo="org/Model-GGUF"):
    info = _fake_info(siblings=siblings)
    with patch("muse.modalities.chat_completion.hf._try_sniff_tools_from_repo", return_value=tools), \
         patch("muse.modalities.chat_completion.hf._try_sniff_context_length_from_repo", return_value=ctx):
        return HF_PLUGIN["resolve"](repo, variant, info)


@pytest.mark.parametrize("sniffed", [True, False])
def test_supports_tools_comes_from_the_template_only(sniffed):
    caps = _resolve(["model-q4_k_m.gguf"], "q4_k_m", tools=sniffed,
                    repo="unsloth/Qwen3.5-4B-GGUF").manifest["capabilities"]
    assert caps["supports_tools"] is sniffed
    assert "chat_format" not in caps


def test_supports_tools_is_absent_when_no_template_is_found():
    caps = _resolve(["model-q4_k_m.gguf"], "q4_k_m", tools=None,
                    repo="unsloth/Qwen3.5-4B-GGUF").manifest["capabilities"]
    assert "supports_tools" not in caps


@pytest.mark.parametrize("template, expected", [
    ("{% if tools %}{{ tools | tojson }}{% endif %}", True),
    ("{% for m in messages %}{{ m.tool_calls }}{% endfor %}", True),
    ("{% for m in messages %}{{ m.content }}{% endfor %}", False),
    ([{"name": "default", "template": "{{ m.content }}"},
      {"name": "tool_use", "template": "{% if tools %}x{% endif %}"}], True),
    (None, None),
    ("", None),
])
def test_sniff_supports_tools_reads_the_template_text(template, expected):
    from muse.modalities.chat_completion.hf import _sniff_supports_tools
    assert _sniff_supports_tools(template) is expected


def test_gguf_manifest_declares_slots_context_and_no_vision():
    caps = _resolve(["model-q4_k_m.gguf"], "q4_k_m").manifest["capabilities"]
    assert caps["parallel_slots"] == 1
    assert caps["context_length"] == 8192
    assert caps["supports_vision"] is False
    for removed in ("parallel", "cont_batching", "cache_prompt", "chat_format", "no_jinja"):
        assert removed not in caps


def test_variant_never_selects_a_vision_projector():
    resolved = _resolve(["model-Q8_0.gguf", "mmproj-Q8_0.gguf", "mmproj-F16.gguf"], "q8_0")
    assert resolved.manifest["capabilities"]["gguf_file"] == "model-Q8_0.gguf"
    from muse.core.resolvers import ResolverError
    with pytest.raises(ResolverError, match="not found"):
        _resolve(["model-Q8_0.gguf", "mmproj-F16.gguf"], "f16")


def test_variant_matching_several_model_files_lists_them():
    from muse.core.resolvers import ResolverError
    files = ["Bolt-E4B-Q8_0.gguf", "Bolt-E4B-draft-Q8_0.gguf", "mmproj-Q8_0.gguf"]
    with pytest.raises(ResolverError) as exc:
        _resolve(files, "q8_0")
    message = str(exc.value)
    assert "Bolt-E4B-Q8_0.gguf" in message
    assert "Bolt-E4B-draft-Q8_0.gguf" in message
    assert "mmproj" not in message


def test_variant_may_name_the_exact_file():
    files = ["Bolt-E4B-Q8_0.gguf", "Bolt-E4B-draft-Q8_0.gguf"]
    resolved = _resolve(files, "Bolt-E4B-Q8_0.gguf")
    assert resolved.manifest["capabilities"]["gguf_file"] == "Bolt-E4B-Q8_0.gguf"
    assert resolved.manifest["model_id"] == "model-gguf-q8-0"


def test_repo_with_only_projectors_is_an_error():
    from muse.core.resolvers import ResolverError
    with pytest.raises(ResolverError, match="mmproj"):
        _resolve(["mmproj-F16.gguf"], "f16")


def test_search_skips_vision_projectors():
    fake_api = MagicMock()
    fake_repo = MagicMock(id="org/repo", downloads=1)
    fake_repo.siblings = [
        MagicMock(rfilename="model-q8_0.gguf", size=1_000_000_000),
        MagicMock(rfilename="mmproj-f16.gguf", size=500_000_000),
    ]
    fake_api.list_models.return_value = [fake_repo]
    rows = list(HF_PLUGIN["search"](fake_api, "x", sort="downloads", limit=5))
    assert [r.uri for r in rows] == ["hf://org/repo@q8_0"]


def test_resolve_variant_match_is_case_insensitive():
    """`Q4_K_M` should match `model-q4_k_m.gguf` (variant matching lowercases input)."""
    info = _fake_info(siblings=["model-q4_k_m.gguf"])
    with patch("muse.modalities.chat_completion.hf._try_sniff_tools_from_repo", return_value=None), \
         patch("muse.modalities.chat_completion.hf._try_sniff_context_length_from_repo", return_value=None):
        result = HF_PLUGIN["resolve"]("org/Model-GGUF", "Q4_K_M", info)
    assert result.manifest["capabilities"]["gguf_file"] == "model-q4_k_m.gguf"


def test_search_yields_search_results_with_modality_tag():
    fake_api = MagicMock()
    fake_repo = MagicMock(id="org/repo", downloads=100)
    fake_repo.siblings = [
        MagicMock(rfilename="model-q4_k_m.gguf", size=2_500_000_000),
    ]
    fake_api.list_models.return_value = [fake_repo]
    rows = list(HF_PLUGIN["search"](fake_api, "qwen", sort="downloads", limit=20))
    assert len(rows) >= 1
    assert all(r.modality == "chat/completion" for r in rows)
    assert all(r.uri.startswith("hf://") for r in rows)


@pytest.mark.parametrize("trained, active", [(40960, 8192), (4096, 4096)])
def test_active_context_is_capped_and_the_trained_maximum_recorded(trained, active):
    info = _fake_info(siblings=["model-q4_k_m.gguf"])
    with patch("muse.modalities.chat_completion.hf._try_sniff_tools_from_repo", return_value=False), \
         patch("muse.modalities.chat_completion.hf._try_sniff_context_length_from_repo", return_value=trained):
        caps = HF_PLUGIN["resolve"]("org/Model-GGUF", "q4_k_m", info).manifest["capabilities"]
    assert caps["context_length"] == active
    assert caps["max_context_length"] == trained


def test_sniff_excludes_vision_encoder_decoder_ocr_repos():
    """install-4: OCR vision-encoder-decoder repos carrying image-text-to-text
    must not be stolen by chat/completion ahead of image/ocr."""
    from types import SimpleNamespace
    from muse.core.resolvers_hf import HFResolver

    # TexTeller-style: image-text-to-text + vision-encoder-decoder tag/config.
    ocr_tag = SimpleNamespace(
        tags=["image-text-to-text", "vision-encoder-decoder"],
        pipeline_tag="image-text-to-text",
        siblings=[],
        config={},
    )
    assert HF_PLUGIN["sniff"](ocr_tag) is False

    ocr_cfg = SimpleNamespace(
        tags=["image-text-to-text"],
        pipeline_tag="image-text-to-text",
        siblings=[],
        config={"model_type": "vision-encoder-decoder"},
    )
    assert HF_PLUGIN["sniff"](ocr_cfg) is False

    # Dual-tagged TrOCR/Nougat: image-to-text + image-text-to-text routes to image/ocr.
    dual_ocr = SimpleNamespace(
        id="org/ocr-model",
        sha="a" * 40,
        tags=["image-to-text", "image-text-to-text"],
        pipeline_tag="image-to-text",
        siblings=[SimpleNamespace(rfilename="config.json", size=1)],
        config={"model_type": "vision-encoder-decoder"},
        card_data=SimpleNamespace(license="mit"),
    )
    assert HF_PLUGIN["sniff"](dual_ocr) is False
    resolver = HFResolver()
    with patch.object(resolver._api, "repo_info", return_value=dual_ocr):
        resolved = resolver.resolve("hf://org/ocr-model")
    assert resolved.manifest["modality"] == "image/ocr"


@pytest.mark.parametrize("model_type", ["qwen2_5_vl", "qwen3_vl", "qwen3_5"])
def test_vlm_sniff_and_resolve_modern_qwen_model_types(model_type):
    from types import SimpleNamespace

    info = SimpleNamespace(
        id="Qwen/Qwen3-VL-4B-Instruct",
        sha="a" * 40,
        tags=[],
        pipeline_tag=None,
        siblings=[SimpleNamespace(rfilename="config.json"), SimpleNamespace(rfilename="model.safetensors")],
        config={"model_type": model_type},
        card_data=SimpleNamespace(license="apache-2.0"),
    )
    assert HF_PLUGIN["sniff"](info) is True
    resolved = HF_PLUGIN["resolve"]("Qwen/Qwen3-VL-4B-Instruct", None, info)
    assert resolved.backend_path.endswith(":HFVisionLanguageModel")
    assert resolved.manifest["capabilities"]["supports_vision"] is True
    assert resolved.manifest["capabilities"]["supports_multi_image"] is True
    assert "torchvision" in resolved.manifest["pip_extras"]
