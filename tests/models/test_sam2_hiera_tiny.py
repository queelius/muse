"""Tests for the bundled sam2_hiera_tiny script.

The script aliases the generic ``SAM2Runtime`` as its ``Model``; detailed
runtime coverage lives in ``tests/modalities/image_segmentation/runtimes/``.
These tests verify the manifest contract and public load/segment behavior
when constructed the way ``load_backend`` invokes ``Model``.
"""
from __future__ import annotations

import importlib
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from muse.modalities.image_segmentation.protocol import (
    CapabilityError,
    SegmentationResult,
)
from muse.modalities.image_segmentation.runtimes import sam2_runtime as sam_mod


def _get_module():
    return importlib.import_module("muse.models.sam2_hiera_tiny")


def _fake_torch():
    fake = MagicMock()
    fake.cuda.is_available.return_value = False
    fake.backends.mps.is_available.return_value = False
    fake.float16 = "float16"
    fake.float32 = "float32"
    fake.inference_mode.return_value.__enter__ = MagicMock(return_value=None)
    fake.inference_mode.return_value.__exit__ = MagicMock(return_value=None)
    return fake


def _load_kwargs(manifest: dict, *, local_dir: str | None = None) -> dict:
    return {
        "hf_repo": manifest["hf_repo"],
        "local_dir": local_dir,
        "model_id": manifest["model_id"],
        **manifest["capabilities"],
    }


def test_model_aliases_sam2_runtime():
    mod = _get_module()
    assert mod.Model is sam_mod.SAM2Runtime


def test_manifest_allow_patterns_and_capabilities():
    m = _get_module().MANIFEST
    caps = m["capabilities"]
    assert m["model_id"] == "sam2-hiera-tiny"
    assert m["modality"] == "image/segmentation"
    assert m["hf_repo"] == "facebook/sam2-hiera-tiny"
    assert caps["supports_automatic"] is True
    assert caps["supports_point_prompts"] is True
    assert caps["supports_box_prompts"] is True
    assert caps["supports_text_prompts"] is False
    assert caps["max_masks"] == 64
    assert any("safetensors" in p for p in m["allow_patterns"])
    assert any("preprocessor_config" in p for p in m["allow_patterns"])


def test_manifest_capabilities_drive_construction_and_segmentation():
    """Constructing Model like load_backend prefers local_dir and segments cleanly."""
    mod = _get_module()
    arr = np.zeros((8, 8), dtype=bool)
    arr[1:4, 2:5] = True
    masks_arr = np.array([[arr]], dtype=bool)
    scores_arr = np.array([[0.91]], dtype=np.float32)

    fake_model = MagicMock()
    fake_model.to.return_value = fake_model
    fake_model.return_value = SimpleNamespace(
        pred_masks=masks_arr, iou_scores=scores_arr,
    )
    fake_amg = MagicMock()
    fake_amg.from_pretrained.return_value = fake_model

    fake_proc = MagicMock()
    fake_proc.post_process_masks.return_value = [masks_arr[0]]
    fake_proc.side_effect = lambda **kw: {
        "pixel_values": MagicMock(),
        "original_sizes": [(8, 8)],
    }
    fake_ap = MagicMock()
    fake_ap.from_pretrained.return_value = fake_proc
    fake_torch = _fake_torch()

    class _FakeImage:
        size = (8, 8)

    with patch.object(sam_mod, "AutoModelForMaskGeneration", fake_amg), \
            patch.object(sam_mod, "AutoProcessor", fake_ap), \
            patch.object(sam_mod, "torch", fake_torch):
        model = mod.Model(**_load_kwargs(mod.MANIFEST, local_dir="/tmp/sam"))
        result = model.segment(_FakeImage(), mode="points", points=[[3, 3]])

    assert fake_amg.from_pretrained.call_args.args[0] == "/tmp/sam"
    assert fake_amg.from_pretrained.call_args.kwargs["torch_dtype"] == "float32"
    assert fake_ap.from_pretrained.call_args.args[0] == "/tmp/sam"
    assert model.model_id == "sam2-hiera-tiny"
    assert model.max_masks == 64
    assert isinstance(result, SegmentationResult)
    assert result.image_size == (8, 8)
    assert result.mode == "points"
    assert result.metadata == {"model": "sam2-hiera-tiny"}
    assert len(result.masks) == 1
    assert result.masks[0].score == pytest.approx(0.91)


def test_segment_text_mode_raises_capability_error():
    mod = _get_module()
    fake_model = MagicMock()
    fake_model.to.return_value = fake_model
    fake_amg = MagicMock()
    fake_amg.from_pretrained.return_value = fake_model
    fake_ap = MagicMock()
    fake_ap.from_pretrained.return_value = MagicMock()

    class _FakeImage:
        size = (8, 8)

    with patch.object(sam_mod, "AutoModelForMaskGeneration", fake_amg), \
            patch.object(sam_mod, "AutoProcessor", fake_ap), \
            patch.object(sam_mod, "torch", _fake_torch()):
        model = mod.Model(**_load_kwargs(mod.MANIFEST))
        with pytest.raises(CapabilityError, match="text-prompted"):
            model.segment(_FakeImage(), mode="text", prompt="cat")


def test_model_raises_when_transformers_missing():
    mod = _get_module()
    with patch.object(sam_mod, "AutoModelForMaskGeneration", None), \
            patch.object(sam_mod, "AutoProcessor", None), \
            patch.object(sam_mod, "_ensure_deps", lambda: None), \
            patch.object(sam_mod, "torch", _fake_torch()):
        with pytest.raises(RuntimeError, match="transformers"):
            mod.Model(**_load_kwargs(mod.MANIFEST))
