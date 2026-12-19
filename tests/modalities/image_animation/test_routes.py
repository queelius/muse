"""Tests for POST /v1/images/animations."""
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from muse.core.registry import ModalityRegistry
from muse.core.server import create_app
from muse.modalities.image_animation import (
    MODALITY, AnimationResult, build_router,
)


class RecordingModel:
    """Captures the kwargs each generate() received."""
    model_id = "fake-anim"
    def __init__(self, capabilities=None):
        self._caps = capabilities or {}
        self.last_kwargs = None
    def generate(self, prompt, **kwargs):
        self.last_kwargs = kwargs
        # Return a 4-frame "animation"
        frames = [Image.new("RGB", (64, 64), (i*50, 100, 150)) for i in range(4)]
        return AnimationResult(
            frames=frames, fps=8, width=64, height=64, seed=-1,
            metadata={"prompt": prompt},
        )


@pytest.fixture
def client_text_only():
    backend = RecordingModel()
    reg = ModalityRegistry()
    reg.register(MODALITY, backend, manifest={
        "model_id": "fake-anim",
        "capabilities": {
            "supports_text_to_animation": True,
            "supports_image_to_animation": False,
        },
    })
    app = create_app(registry=reg, routers={MODALITY: build_router(reg)})
    return TestClient(app), backend


@pytest.fixture
def client_img2vid():
    backend = RecordingModel()
    reg = ModalityRegistry()
    reg.register(MODALITY, backend, manifest={
        "model_id": "fake-anim",
        "capabilities": {
            "supports_text_to_animation": True,
            "supports_image_to_animation": True,
        },
    })
    app = create_app(registry=reg, routers={MODALITY: build_router(reg)})
    return TestClient(app), backend


def test_post_returns_webp_by_default(client_text_only):
    client, backend = client_text_only
    r = client.post("/v1/images/animations", json={
        "prompt": "a cat playing", "model": "fake-anim",
    })
    assert r.status_code == 200
    body = r.json()
    assert "data" in body
    assert len(body["data"]) == 1
    import base64
    asset = base64.b64decode(body["data"][0]["b64_json"])
    assert asset[:4] == b"RIFF"
    assert asset[8:12] == b"WEBP"
    assert body["metadata"]["format"] == "webp"
    assert backend.last_kwargs["frames"] == 16


@pytest.mark.parametrize("overrides", [{}, {"size": "512x512"}])
def test_default_animation_size_counts_toward_budget(client_text_only, monkeypatch, overrides):
    from muse.modalities.image_animation import routes

    client, backend = client_text_only
    monkeypatch.setattr(routes, "_MAX_REQUEST_PIXEL_FRAMES", 512 * 512 * 16 - 1)
    response = client.post("/v1/images/animations", json={"prompt": "clouds", **overrides})
    assert response.status_code == 422
    assert backend.last_kwargs is None


def test_post_response_format_gif(client_text_only):
    client, _ = client_text_only
    r = client.post("/v1/images/animations", json={
        "prompt": "x", "model": "fake-anim", "response_format": "gif",
    })
    assert r.status_code == 200
    import base64
    asset = base64.b64decode(r.json()["data"][0]["b64_json"])
    assert asset[:6] in (b"GIF87a", b"GIF89a")


def test_post_response_format_frames_b64(client_text_only):
    client, _ = client_text_only
    r = client.post("/v1/images/animations", json={
        "prompt": "x", "model": "fake-anim", "response_format": "frames_b64",
    })
    assert r.status_code == 200
    body = r.json()
    assert len(body["data"]) == 4  # 4 frames
    for entry in body["data"]:
        import base64
        png = base64.b64decode(entry["b64_json"])
        assert png[:8] == b"\x89PNG\r\n\x1a\n"


def test_post_image_with_text_only_model_returns_400(client_text_only):
    """Model with supports_image_to_animation=False rejects image input."""
    client, _ = client_text_only
    r = client.post("/v1/images/animations", json={
        "prompt": "x", "model": "fake-anim",
        "image": "data:image/png;base64,iVBORw0KGgo=",
    })
    assert r.status_code == 400
    assert "image-to-animation" in r.json()["error"]["message"].lower()


def test_post_image_with_img2vid_model_passes_through(client_img2vid):
    """Model with supports_image_to_animation=True accepts image input."""
    import base64, io
    img = Image.new("RGB", (64, 64), (255, 0, 0))
    buf = io.BytesIO(); img.save(buf, format="PNG")
    data_url = f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}"

    client, backend = client_img2vid
    r = client.post("/v1/images/animations", json={
        "prompt": "x", "model": "fake-anim",
        "image": data_url, "strength": 0.6,
    })
    assert r.status_code == 200
    # Backend received a PIL image as init_image
    assert backend.last_kwargs.get("init_image") is not None
    assert backend.last_kwargs.get("strength") == 0.6


def test_post_closes_decoded_init_image(client_img2vid):
    client, _backend = client_img2vid
    decoded = MagicMock()

    with patch(
        "muse.modalities.image_animation.routes.decode_image_input",
        new=AsyncMock(return_value=decoded),
    ):
        response = client.post("/v1/images/animations", json={
            "prompt": "x",
            "model": "fake-anim",
            "image": "data:image/png;base64,eA==",
        })

    assert response.status_code == 200, response.text
    decoded.close.assert_called_once_with()


def test_post_unknown_model_returns_404(client_text_only):
    client, _ = client_text_only
    r = client.post("/v1/images/animations", json={
        "prompt": "x", "model": "nonexistent",
    })
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "model_not_found"


def test_post_loop_default_true(client_text_only):
    """Default loop=true encodes infinite-loop WebP."""
    client, _ = client_text_only
    r1 = client.post("/v1/images/animations", json={
        "prompt": "x", "model": "fake-anim",
    })
    r2 = client.post("/v1/images/animations", json={
        "prompt": "x", "model": "fake-anim", "loop": False,
    })
    assert r1.json()["data"][0]["b64_json"] != r2.json()["data"][0]["b64_json"]


def test_post_invalid_response_format_returns_400(client_text_only):
    client, _ = client_text_only
    r = client.post("/v1/images/animations", json={
        "prompt": "x", "model": "fake-anim", "response_format": "avi",
    })
    assert r.status_code in (400, 422)


def test_post_frames_out_of_range_rejected(client_text_only):
    client, _ = client_text_only
    r = client.post("/v1/images/animations", json={
        "prompt": "x", "model": "fake-anim", "frames": 999,
    })
    assert r.status_code in (400, 422)


def test_post_oversized_dimensions_rejected_before_backend(client_text_only):
    client, backend = client_text_only
    r = client.post("/v1/images/animations", json={
        "prompt": "x", "model": "fake-anim", "size": "99999x99999",
    })
    assert r.status_code == 422
    assert backend.last_kwargs is None


def test_post_excessive_pixel_frame_workload_rejected(client_text_only):
    client, backend = client_text_only
    r = client.post("/v1/images/animations", json={
        "prompt": "x", "model": "fake-anim", "size": "2048x1024",
        "frames": 64, "n": 4,
    })
    assert r.status_code == 422
    assert backend.last_kwargs is None


def test_backend_error_returns_openai_envelope():
    """Finding 2 (v0.58.1 review): routes.py ~96-98 calls model.generate()
    with no local try/except, so a backend exception used to escape as
    FastAPI's bare `{"detail": "Internal Server Error"}`. create_app's
    global exception handler must catch it and return the documented
    OpenAI envelope instead."""

    class _RaisingModel:
        model_id = "fake-anim-raising"

        def generate(self, prompt, **kwargs):
            raise RuntimeError("secret /internal/weights/path")

    reg = ModalityRegistry()
    reg.register(MODALITY, _RaisingModel(), manifest={
        "model_id": "fake-anim-raising",
        "capabilities": {"supports_text_to_animation": True},
    })
    app = create_app(registry=reg, routers={MODALITY: build_router(reg)})
    client = TestClient(app, raise_server_exceptions=False)

    r = client.post("/v1/images/animations", json={
        "prompt": "x", "model": "fake-anim-raising",
    })
    assert r.status_code == 500
    body = r.json()
    assert "detail" not in body
    assert body["error"]["code"] == "internal_error"
    assert "secret /internal/weights/path" not in r.text


def test_mp4_without_imageio_is_400_before_generation(client_text_only):
    client, backend = client_text_only
    with patch(
        "muse.modalities._common.video_codec._try_import_imageio",
        return_value=None,
    ):
        r = client.post("/v1/images/animations", json={
            "prompt": "x", "model": "fake-anim", "response_format": "mp4",
        })
    assert r.status_code == 400
    assert "imageio" in r.json()["error"]["message"]
    assert backend.last_kwargs is None


def test_encoding_runs_off_the_event_loop(client_text_only, monkeypatch):
    from muse.modalities.image_animation import routes as anim_routes
    from tests.modalities.loop_spy import spy_on

    client, _backend = client_text_only
    seen: list[bool] = []
    spy_on(monkeypatch, anim_routes, "encode_webp", seen)
    r = client.post("/v1/images/animations", json={
        "prompt": "x", "model": "fake-anim", "n": 2,
    })
    assert r.status_code == 200, r.text
    assert seen == [False, False]


def test_animation_frames_closed_after_encoding(client_text_only, monkeypatch):
    client, backend = client_text_only
    produced = []
    real = backend.generate

    def _generate(prompt, **kwargs):
        result = real(prompt, **kwargs)
        produced.extend(result.frames)
        return result

    backend.generate = _generate
    r = client.post("/v1/images/animations", json={"prompt": "x", "model": "fake-anim"})
    assert r.status_code == 200
    # A closed PIL image has no raster; load() then fails.
    for frame in produced:
        with pytest.raises(ValueError):
            frame.load()


@pytest.mark.parametrize("frames,cap_key", [
    (4, "min_frames"),
    (32, "max_frames"),
])
def test_frames_outside_model_capability_bounds_is_400(frames, cap_key):
    backend = RecordingModel()
    reg = ModalityRegistry()
    reg.register(MODALITY, backend, manifest={
        "model_id": "fake-anim",
        "capabilities": {
            "min_frames": 8,
            "max_frames": 24,
            "default_size": [64, 64],
        },
    })
    client = TestClient(create_app(registry=reg, routers={MODALITY: build_router(reg)}))
    r = client.post("/v1/images/animations", json={
        "prompt": "fire", "model": "fake-anim", "frames": frames,
    })
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "invalid_parameter"
    assert cap_key in r.json()["error"]["message"]
    assert backend.last_kwargs is None


@pytest.mark.parametrize("bad_seed", [-1, 2**63])
def test_seed_out_of_bounds_rejected(client_text_only, bad_seed):
    client, backend = client_text_only
    r = client.post("/v1/images/animations", json={
        "prompt": "x", "model": "fake-anim", "seed": bad_seed,
    })
    assert r.status_code == 422
    assert backend.last_kwargs is None
