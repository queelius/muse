"""Tests for video_generation codec.

mp4 + webm both use imageio (lazy import). frames_b64 uses Pillow only.
Heavy deps (imageio, ffmpeg) are mocked so tests run without the
optional install.
"""
from __future__ import annotations

from unittest.mock import patch

import pytest
from PIL import Image
from tests.modalities._common.fake_imageio import FakeImageIO

from muse.modalities.video_generation.codec import (
    UnsupportedFormatError,
    encode_frames_b64,
    encode_mp4,
    encode_webm,
)


def _frames(n=3, w=64, h=64):
    return [
        Image.new("RGB", (w, h), color=(i * 40, 100, 200)) for i in range(n)
    ]


def test_encode_mp4_raises_when_imageio_unavailable():
    with patch(
        "muse.modalities._common.video_codec._try_import_imageio",
        return_value=None,
    ):
        with pytest.raises(UnsupportedFormatError, match="imageio"):
            encode_mp4(_frames(), fps=8)


def test_encode_mp4_calls_imageio_with_h264():
    imageio = FakeImageIO()
    with patch("muse.modalities._common.video_codec._try_import_imageio", return_value=imageio):
        out = encode_mp4(_frames(n=3), fps=12)
    assert out == b"video:h264:12:3"
    assert imageio.calls[0]["format"] == "mp4"
    assert imageio.calls[0]["quality"] == 8


@pytest.mark.parametrize("encode", [encode_mp4, encode_webm])
def test_no_frames_rejected_before_opening_writer(encode):
    imageio = FakeImageIO()
    with patch("muse.modalities._common.video_codec._try_import_imageio", return_value=imageio):
        with pytest.raises(ValueError, match="empty"):
            encode([], fps=8)
    assert not imageio.calls


@pytest.mark.parametrize("encode", [encode_mp4, encode_webm])
def test_writes_frame_before_converting_the_next(encode):
    import numpy as np

    imageio = FakeImageIO()

    class Frames(list):
        def __iter__(self):
            for i, frame in enumerate(super().__iter__()):
                yield frame
                assert len(imageio.calls[0]["pixels"]) == i + 1

    pixels = np.full((8, 16, 3), 23, dtype=np.uint8)
    pixels.setflags(write=False)
    frames = Frames([
        Image.new("RGBA", (16, 8), (1, 2, 3, 4)),
        np.full((8, 16), 0.5, dtype=np.float32),
        pixels, pixels[:, ::-1],
    ])
    with patch("muse.modalities._common.video_codec._try_import_imageio", return_value=imageio):
        encode(frames, fps=24)
    assert imageio.calls[0]["pixels"] == [(1, 2, 3), (127,) * 3, (23,) * 3, (23,) * 3]


def test_encode_webm_raises_when_imageio_unavailable():
    with patch("muse.modalities._common.video_codec._try_import_imageio", return_value=None):
        with pytest.raises(UnsupportedFormatError, match="imageio"):
            encode_webm(_frames(), fps=8)


def test_encode_webm_calls_imageio_with_vp9():
    imageio = FakeImageIO()
    with patch("muse.modalities._common.video_codec._try_import_imageio", return_value=imageio):
        out = encode_webm(_frames(n=2), fps=24)
    assert out == b"video:vp9:24:2"
    assert imageio.calls[0]["format"] == "webm"


def test_encode_webm_restarts_at_frame_zero_on_vp9_failure():
    imageio = FakeImageIO(fail=("vp9",))
    with patch("muse.modalities._common.video_codec._try_import_imageio", return_value=imageio):
        out = encode_webm(_frames(), fps=24)
    assert out == b"video:vp8:24:3"
    assert [call["codec"] for call in imageio.calls] == ["vp9", "vp8"]
    assert imageio.calls[1]["pixels"] == [(i * 40, 100, 200) for i in range(3)]


def test_encode_webm_falls_back_on_empty_output():
    imageio = FakeImageIO(empty=("vp9",))
    with patch("muse.modalities._common.video_codec._try_import_imageio", return_value=imageio):
        assert encode_webm(_frames(), fps=24) == b"video:vp8:24:3"
    assert [call["codec"] for call in imageio.calls] == ["vp9", "vp8"]


@pytest.mark.parametrize("encode", [encode_mp4, encode_webm])
def test_video_refuses_empty_output(encode):
    imageio = FakeImageIO(empty=("h264", "vp9", "vp8"))
    with patch("muse.modalities._common.video_codec._try_import_imageio", return_value=imageio):
        with pytest.raises(UnsupportedFormatError):
            encode(_frames(), fps=24)


def test_encode_webm_propagates_frame_errors_without_retrying():
    imageio = FakeImageIO()
    frames = _frames()
    with patch("muse.modalities._common.video_codec._try_import_imageio", return_value=imageio), \
            patch("muse.modalities._common.video_codec.to_pil",
                  side_effect=[frames[0], RuntimeError("CUDA out of memory")]):
        with pytest.raises(RuntimeError, match="CUDA out of memory"):
            encode_webm(frames, fps=24)
    assert [call["codec"] for call in imageio.calls] == ["vp9"]


def test_encode_webm_raises_when_both_vp9_and_vp8_fail():
    imageio = FakeImageIO(fail=("vp9", "vp8"))
    with patch("muse.modalities._common.video_codec._try_import_imageio", return_value=imageio):
        with pytest.raises(UnsupportedFormatError, match="vp9 and vp8"):
            encode_webm(_frames(), fps=24)


def test_encode_frames_b64_returns_per_frame_base64():
    out = encode_frames_b64(_frames(n=3))
    assert isinstance(out, list)
    assert len(out) == 3
    import base64
    for entry in out:
        png = base64.b64decode(entry)
        assert png[:8] == b"\x89PNG\r\n\x1a\n"


def test_encode_frames_b64_handles_numpy_input():
    """Backends may return numpy arrays; codec should normalize to PIL."""
    import numpy as np
    arrays = [np.zeros((16, 16, 3), dtype=np.uint8) for _ in range(2)]
    out = encode_frames_b64(arrays)
    assert len(out) == 2
    import base64
    for entry in out:
        png = base64.b64decode(entry)
        assert png[:8] == b"\x89PNG\r\n\x1a\n"


def test_encode_frames_b64_handles_float_numpy_input():
    """Float arrays in [0, 1] are scaled into uint8 [0, 255]."""
    import numpy as np
    arrays = [np.full((8, 8, 3), 0.5, dtype=np.float32) for _ in range(2)]
    out = encode_frames_b64(arrays)
    assert len(out) == 2


# --- frame_dimensions: (width, height) for PIL / numpy / torch frames ---
# Regression for the "'int' object is not subscriptable" crash: the old
# generate() paths did getattr(frame, "size", (w, h))[0], but a numpy
# frame's .size is an int (element count), which crashed. Diffusers video
# pipelines return numpy frames by default, so wan/cog inference hit this
# the first time either model successfully loaded.

def test_frame_dimensions_pil_returns_w_h():
    from PIL import Image
    from muse.modalities.video_generation.codec import frame_dimensions
    img = Image.new("RGB", (64, 48))  # PIL size is (width, height)
    assert frame_dimensions(img) == (64, 48)


def test_frame_dimensions_numpy_hwc_returns_w_h():
    import numpy as np
    from muse.modalities.video_generation.codec import frame_dimensions
    arr = np.zeros((48, 64, 3), dtype=np.uint8)  # HWC: H=48, W=64
    assert frame_dimensions(arr) == (64, 48)


def test_frame_dimensions_numpy_size_int_trap_regression():
    import numpy as np
    from muse.modalities.video_generation.codec import frame_dimensions
    arr = np.zeros((10, 20, 3), dtype=np.uint8)
    # the trap the old code fell into: numpy .size is an int, not (w, h)
    assert isinstance(arr.size, int)
    # frame_dimensions must ignore .size and read the array shape instead
    assert frame_dimensions(arr) == (20, 10)


def test_frame_dimensions_float_frame_normalizes():
    import numpy as np
    from muse.modalities.video_generation.codec import frame_dimensions
    arr = np.zeros((32, 40, 3), dtype=np.float32)  # float in [0, 1]
    assert frame_dimensions(arr) == (40, 32)
