"""Unit tests for the ``image/inpaint`` modality (protocol, codec, routes, runtime)."""
from __future__ import annotations

import base64
import io
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from muse.core.registry import ModalityRegistry
from muse.core.server import create_app
from muse.modalities import image_inpaint
from muse.modalities.image_inpaint.protocol import (
    ImageInpaintModel,
    InpaintOptions,
    InpaintResult,
)
from muse.modalities.image_inpaint.runtimes import lama as lama_mod


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class FakeInpaintModel:
    model_id = "fake-lama"

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def inpaint(
        self,
        image: Any,
        mask: Any,
        options: InpaintOptions | None = None,
    ) -> InpaintResult:
        opts = options or InpaintOptions()
        self.calls.append({"size": image.size, "mask_size": mask.size, "options": opts})
        out = Image.new("RGB", image.size, (80, 160, 200))
        return InpaintResult(
            image=out,
            width=image.size[0],
            height=image.size[1],
            masked_fraction=0.25,
            model_id=self.model_id,
            elapsed_ms=9,
            metadata={"device": "cpu"},
        )


def _make_client(model: FakeInpaintModel) -> TestClient:
    reg = ModalityRegistry()
    reg.register(image_inpaint.MODALITY, model)
    app = create_app(
        registry=reg,
        routers={image_inpaint.MODALITY: image_inpaint.build_router(reg)},
    )
    return TestClient(app)


def test_modality_exports_and_protocol() -> None:
    assert image_inpaint.MODALITY == "image/inpaint"
    assert image_inpaint.MODEL_OPTIONAL_PATHS == ("/v1/images/inpaint",)
    route = image_inpaint.DISCOVERY["routes"][0]
    assert route["path"] == "/v1/images/inpaint"
    assert route["file_fields"] == ["image", "mask"]
    fake = FakeInpaintModel()
    assert isinstance(fake, ImageInpaintModel)
    probe = image_inpaint.PROBE_DEFAULTS["call"](fake)
    assert probe["width"] == 64 and probe["height"] == 64


def test_route_inpaint_json_and_png_and_validation() -> None:
    fake = FakeInpaintModel()
    client = _make_client(fake)
    img_bytes = _png_bytes(Image.new("RGB", (32, 24), (10, 20, 30)))
    mask_bytes = _png_bytes(Image.new("L", (32, 24), 255))

    # JSON default response
    r = client.post(
        "/v1/images/inpaint",
        files={
            "image": ("img.png", img_bytes, "image/png"),
            "mask": ("mask.png", mask_bytes, "image/png"),
        },
        data={"dilate_mask": "4", "invert_mask": "true"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "image.inpaint"
    assert body["model"] == "fake-lama"
    assert body["width"] == 32 and body["height"] == 24
    decoded = Image.open(io.BytesIO(base64.b64decode(body["data"][0]["b64_json"])))
    assert decoded.size == (32, 24)
    assert fake.calls[0]["options"].dilate_mask == 4
    assert fake.calls[0]["options"].invert_mask is True

    # Raw PNG response
    r_png = client.post(
        "/v1/images/inpaint",
        files={
            "image": ("img.png", img_bytes, "image/png"),
            "mask": ("mask.png", mask_bytes, "image/png"),
        },
        data={"response_format": "png"},
    )
    assert r_png.status_code == 200
    assert r_png.headers["content-type"] == "image/png"
    assert Image.open(io.BytesIO(r_png.content)).size == (32, 24)

    # Validation error
    r_bad = client.post(
        "/v1/images/inpaint",
        files={
            "image": ("img.png", img_bytes, "image/png"),
            "mask": ("mask.png", mask_bytes, "image/png"),
        },
        data={"dilate_mask": "999"},
    )
    assert r_bad.status_code == 400
    assert r_bad.json()["error"]["code"] == "invalid_parameter"


def test_lama_runtime_padding_compositing_and_empty_mask(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ckpt = tmp_path / "big-lama.pt"
    ckpt.write_bytes(b"fake-jit")

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = arr

        def to(self, *args: Any, **kwargs: Any) -> "_FakeTensor":
            return self

        def detach(self) -> "_FakeTensor":
            return self

        def numpy(self) -> np.ndarray:
            return self.arr

        def __getitem__(self, idx: Any) -> "_FakeTensor":
            return _FakeTensor(self.arr[idx])

    seen_shapes: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    class _FakeJitModel:
        def eval(self) -> "_FakeJitModel":
            return self

        def __call__(self, img_t: _FakeTensor, mask_t: _FakeTensor) -> _FakeTensor:
            seen_shapes.append((img_t.arr.shape, mask_t.arr.shape))
            # Return solid green [0, 255] matching padded shape.
            b, c, h, w = img_t.arr.shape
            out = np.zeros((b, c, h, w), dtype=np.float32)
            out[:, 1, :, :] = 200.0
            return _FakeTensor(out)

    fake_torch = SimpleNamespace(
        float32="float32",
        cuda=SimpleNamespace(is_available=lambda: False),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
        jit=SimpleNamespace(load=lambda path, map_location=None: _FakeJitModel()),
        from_numpy=lambda arr: _FakeTensor(arr),
        inference_mode=lambda: nullcontext(),
    )

    monkeypatch.setattr(lama_mod, "torch", fake_torch)
    monkeypatch.setattr(lama_mod, "np", np)
    monkeypatch.setattr(lama_mod, "PILImage", Image)
    from PIL import ImageFilter
    monkeypatch.setattr(lama_mod, "PILImageFilter", ImageFilter)

    model = lama_mod.LamaInpaintModel(
        hf_repo="fashn-ai/LaMa",
        local_dir=str(tmp_path),
        device="auto",
    )

    # Non-multiple-of-8 image (13x11) with center mask
    src = Image.new("RGB", (13, 11), (100, 50, 25))
    mask_arr = np.zeros((11, 13), dtype=np.uint8)
    mask_arr[3:7, 4:9] = 255
    res = model.inpaint(src, Image.fromarray(mask_arr, mode="L"))
    assert res.width == 13 and res.height == 11
    # Padded to 16x16
    assert seen_shapes[0] == ((1, 3, 16, 16), (1, 1, 16, 16))
    out_arr = np.asarray(res.image)
    # Unmasked corner preserved pixel-exact
    assert tuple(out_arr[0, 0]) == (100, 50, 25)
    # Masked center received green prediction
    assert tuple(out_arr[5, 6]) == (0, 200, 0)

    # Empty mask short-circuits without calling model
    empty_res = model.inpaint(src, Image.new("L", (13, 11), 0))
    assert empty_res.masked_fraction == 0.0
    assert empty_res.metadata["skipped_empty_mask"] is True
    assert len(seen_shapes) == 1


def test_lama_torchscript_loader_resolves_real_torch_and_guards_removal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    import torch

    ckpt = tmp_path / "big-lama.pt"
    ckpt.write_bytes(b"fake-jit")
    seen: list[tuple[str, Any]] = []
    sentinel = object()

    def _fake_load(path: str, map_location: Any = None) -> Any:
        seen.append((path, map_location))
        return sentinel

    if callable(getattr(torch.jit, "load", None)):
        monkeypatch.setattr(torch.jit, "load", _fake_load)
    else:
        monkeypatch.setattr(torch.jit._serialization, "load", _fake_load)

    loaded = lama_mod._load_torchscript(str(ckpt), "cpu", torch)
    assert loaded is sentinel
    assert seen == [(str(ckpt), "cpu")]

    # When both public and private TorchScript loaders are gone, fail clearly.
    no_jit_torch = SimpleNamespace(jit=SimpleNamespace())
    with pytest.raises(RuntimeError, match="torch<2.16"):
        lama_mod._load_torchscript(str(ckpt), "cpu", no_jit_torch)
