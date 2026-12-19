"""Unit tests for the declarative simple_plugin HF plugin builder and helpers."""
from __future__ import annotations

import importlib.util
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from muse.core.discovery import REQUIRED_HF_PLUGIN_KEYS
from muse.core.resolvers import ResolverError
from muse.modalities._common.hf_plugin_helpers import (
    diffusers_patterns,
    has_required_files,
    has_sibling,
    simple_plugin,
    transformers_patterns,
)

_SHA = "a" * 40


def _info(
    repo_id: str = "org/model",
    *,
    files: tuple[str, ...] = ("config.json", "model.safetensors"),
    tags: tuple[str, ...] = (),
    sha: str | None = _SHA,
    license_name: str | None = "mit",
    config: dict | None = None,
):
    return SimpleNamespace(
        id=repo_id,
        siblings=[SimpleNamespace(rfilename=f) for f in files],
        tags=list(tags),
        sha=sha,
        card_data=SimpleNamespace(license=license_name) if license_name else None,
        config=config or {},
    )


def test_simple_plugin_validates_search_configuration():
    base = dict(
        modality="text/rerank",
        runtime_path="a.b:C",
        pip_extras=("torch>=2.1.0",),
        priority=115,
        sniff=lambda info: True,
        description="Test",
    )
    with pytest.raises(ValueError, match="exactly one"):
        simple_plugin(**base)
    with pytest.raises(ValueError, match="exactly one"):
        simple_plugin(**base, search_tag="x", search=lambda *a, **kw: iter(()))
    with pytest.raises(ValueError, match="search_keep"):
        simple_plugin(
            **base,
            search=lambda *a, **kw: iter(()),
            search_keep=lambda repo: True,
        )


def test_simple_plugin_resolves_manifest_revision_and_fresh_capabilities(tmp_path):
    calls: list[dict] = []

    def fake_dl(**kwargs):
        calls.append(kwargs)
        return str(tmp_path / "snap")

    plugin = simple_plugin(
        modality="text/summarization",
        runtime_path="muse.modalities.text_summarization.runtimes.bart_seq2seq:BartSeq2SeqRuntime",
        pip_extras=("torch>=2.1.0",),
        system_packages=("ffmpeg",),
        priority=110,
        sniff=lambda info: True,
        description="Summarizer",
        capabilities={"device": "auto", "sizes": [512, 512]},
        allow_patterns=transformers_patterns("*.model"),
        search_tag="summarization",
        snapshot_download_fn=fake_dl,
    )
    assert set(REQUIRED_HF_PLUGIN_KEYS).issubset(plugin)

    resolved_a = plugin["resolve"]("Org/My-Model", None, _info("Org/My-Model"))
    resolved_a.manifest["capabilities"]["sizes"][0] = 999
    resolved_b = plugin["resolve"]("Org/My-Model", None, _info("Org/My-Model", sha="z" * 40))

    assert resolved_a.manifest["model_id"] == "my-model"
    assert resolved_a.manifest["description"] == "Summarizer: Org/My-Model"
    assert resolved_a.manifest["license"] == "mit"
    assert resolved_a.manifest["revision"] == _SHA
    assert resolved_a.manifest["system_packages"] == ["ffmpeg"]
    assert resolved_b.manifest["capabilities"]["sizes"] == [512, 512]
    assert "revision" not in resolved_b.manifest

    out = resolved_a.download(tmp_path)
    assert out == tmp_path / "snap"
    assert calls[0]["revision"] == _SHA
    assert tuple(calls[0]["allow_patterns"]) == resolved_a.allow_patterns
    assert "*.model" in calls[0]["allow_patterns"]

    resolved_b.download(tmp_path)
    assert "revision" not in calls[1]


def test_simple_plugin_required_files_and_validate_raise_resolver_error():
    def reject_org(repo_id: str, variant: str | None, info) -> None:
        if not repo_id.startswith("trusted/"):
            raise ResolverError(f"unsupported repo {repo_id!r}")

    plugin = simple_plugin(
        modality="audio/alignment",
        runtime_path="a.b:C",
        pip_extras=(),
        priority=90,
        sniff=lambda info: True,
        validate=reject_org,
        required_files=("config.json", "model.safetensors"),
        description="Aligner",
        search_tag="audio",
    )

    with pytest.raises(ResolverError, match="unsupported repo"):
        plugin["resolve"]("other/model", None, _info("other/model"))

    with pytest.raises(ResolverError, match="model.safetensors"):
        plugin["resolve"]("trusted/model", None, _info("trusted/model", files=("config.json",)))


def test_simple_plugin_single_file_load_and_dynamic_snapshot_patch(tmp_path, monkeypatch):
    """Single-file spec_from_file_location load exposes patchable snapshot_download."""
    plugin_file = tmp_path / "hf.py"
    plugin_file.write_text(
        "from muse.modalities._common.hf_plugin_helpers import simple_plugin, transformers_patterns\n"
        "HF_PLUGIN = simple_plugin(\n"
        "    modality='audio/classification',\n"
        "    runtime_path='a.b:C',\n"
        "    pip_extras=(),\n"
        "    priority=110,\n"
        "    sniff=lambda info: True,\n"
        "    description='Classifier',\n"
        "    allow_patterns=transformers_patterns('tokenizer*'),\n"
        "    search_tag='audio-classification',\n"
        ")\n",
        encoding="utf-8",
    )
    spec = importlib.util.spec_from_file_location("standalone_simple_plugin_test", plugin_file)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert hasattr(mod, "snapshot_download")
    dl = MagicMock(return_value=str(tmp_path / "weights"))
    monkeypatch.setattr(mod, "snapshot_download", dl)

    resolved = mod.HF_PLUGIN["resolve"]("org/cls", None, _info("org/cls"))
    assert resolved.download(tmp_path) == tmp_path / "weights"
    dl.assert_called_once()
    assert dl.call_args.kwargs["revision"] == _SHA
    assert "tokenizer*" in dl.call_args.kwargs["allow_patterns"]


def test_simple_plugin_dynamic_runtime_description_and_capabilities():
    plugin = simple_plugin(
        modality="text/classification",
        runtime_path="mod:DefaultRuntime",
        resolve_runtime=lambda repo_id, info: (
            "mod:ZeroShotRuntime" if "zero-shot" in info.tags else "mod:DefaultRuntime"
        ),
        pip_extras=(),
        priority=200,
        sniff=lambda info: True,
        description=lambda repo_id, info: f"ZS:{repo_id}" if "zero-shot" in info.tags else f"CLS:{repo_id}",
        capabilities=lambda repo_id, info, rev: {"rev_seen": rev is not None, "zs": "zero-shot" in info.tags},
        search_tag="text-classification",
    )

    zs = plugin["resolve"]("org/nli", None, _info("org/nli", tags=("zero-shot",)))
    assert zs.backend_path == "mod:ZeroShotRuntime"
    assert zs.manifest["description"] == "ZS:org/nli"
    assert zs.manifest["capabilities"] == {"rev_seen": True, "zs": True}


@pytest.mark.parametrize(
    ("files", "include_bin", "expected_present", "expected_absent"),
    [
        (
            ("model_index.json", "unet/model.fp16.safetensors"),
            False,
            ("*/*.fp16.safetensors", "tokenizer/*"),
            ("*/*.safetensors", "*/*.fp16.bin"),
        ),
        (
            ("model_index.json", "unet/model.fp16.safetensors"),
            True,
            ("*/*.fp16.safetensors", "*/*.fp16.bin", "tokenizer/*"),
            ("*/*.safetensors", "*/*.bin"),
        ),
        (
            ("model_index.json", "unet/model.safetensors"),
            True,
            ("*/*.safetensors", "*/*.bin", "tokenizer/*"),
            ("*/*.fp16.safetensors",),
        ),
    ],
)
def test_pattern_and_sibling_helpers(files, include_bin, expected_present, expected_absent):
    info = _info(files=files)
    assert has_sibling(info, "model_index.json") is True
    assert has_sibling(info, "missing.json") is False
    assert has_required_files(info, files) is True
    assert has_required_files(info, (*files, "missing.json")) is False

    patterns = diffusers_patterns("tokenizer/*", include_bin=include_bin)(info)
    for pat in expected_present:
        assert pat in patterns
    for pat in expected_absent:
        assert pat not in patterns

    t_patterns = transformers_patterns("*.json", "*.py", "*.py")(info)
    assert t_patterns.count("*.json") == 1
    assert t_patterns.count("*.py") == 1
