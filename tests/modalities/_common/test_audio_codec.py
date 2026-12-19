"""Tests for the shared audio encoder table in `_common.audio_codec`."""
from __future__ import annotations

import io
import wave
from types import SimpleNamespace

import numpy as np
import pytest

import muse.modalities._common.audio_codec as audio_codec
from muse.modalities._common.audio_codec import (
    AUDIO_ENCODERS,
    AudioFormatError,
    UnsupportedFormatError,
    content_type_for,
    encode_audio,
    normalize_audio_shape,
)
from muse.modalities.audio_generation import codec as gen_codec
from muse.modalities.audio_process import codec as proc_codec
from muse.modalities.audio_separation import codec as sep_codec


def _mono(n: int = 1600) -> np.ndarray:
    return np.linspace(-0.5, 0.5, n, dtype=np.float32)


def _stereo(n: int = 1600) -> np.ndarray:
    left = _mono(n)
    return np.stack([left, -left], axis=1)


def test_encoder_table_covers_all_standard_formats():
    assert set(AUDIO_ENCODERS) == {"wav", "flac", "opus", "mp3"}
    assert content_type_for("wav") == "audio/wav"
    assert content_type_for("flac") == "audio/flac"
    assert content_type_for("opus") == "audio/ogg"
    assert content_type_for("mp3") == "audio/mpeg"


def test_unsupported_format_error_shared_across_modalities():
    assert issubclass(UnsupportedFormatError, AudioFormatError)
    assert issubclass(UnsupportedFormatError, ValueError)
    assert gen_codec.UnsupportedFormatError is UnsupportedFormatError
    assert proc_codec.UnsupportedFormatError is UnsupportedFormatError


def test_encode_audio_and_content_type_respect_allowed_subset():
    wav = encode_audio(_mono(), 16000, 1, "wav", allowed=("wav", "flac"))
    assert wav[:4] == b"RIFF"
    assert content_type_for("wav", allowed=("wav", "flac")) == "audio/wav"

    with pytest.raises(UnsupportedFormatError):
        encode_audio(_mono(), 16000, 1, "mp3", allowed=("wav", "flac"))
    with pytest.raises(KeyError):
        content_type_for("mp3", allowed=("wav", "flac"))
    with pytest.raises(UnsupportedFormatError):
        encode_audio(_mono(), 16000, 1, "aac")


def test_normalize_audio_shape_accepts_mono_column_and_rejects_mismatch():
    col = _mono(100).reshape(100, 1)
    assert normalize_audio_shape(col, 1).shape == (100,)
    assert normalize_audio_shape(_stereo(100), 2).shape == (100, 2)

    with pytest.raises(ValueError, match="channels"):
        normalize_audio_shape(_mono(100), 2)
    with pytest.raises(ValueError, match="channels"):
        normalize_audio_shape(_stereo(100), 1)
    with pytest.raises(ValueError, match="channels"):
        normalize_audio_shape(_stereo(100), 3)


def test_encode_flac_clips_and_writes_via_soundfile(monkeypatch):
    seen: dict[str, object] = {}

    def fake_write(buf, arr, sr, *, format):
        seen["shape"] = arr.shape
        seen["dtype"] = arr.dtype
        seen["min"] = float(arr.min())
        seen["max"] = float(arr.max())
        seen["sr"] = sr
        seen["format"] = format
        buf.write(b"fLaC-fake")

    monkeypatch.setattr(
        audio_codec, "_try_import_soundfile", lambda: SimpleNamespace(write=fake_write),
    )
    hot = np.array([2.0, -2.0, 0.25], dtype=np.float32)
    out = encode_audio(hot, 24000, 1, "flac")
    assert out == b"fLaC-fake"
    assert seen == {
        "shape": (3,),
        "dtype": np.float32,
        "min": -1.0,
        "max": 1.0,
        "sr": 24000,
        "format": "FLAC",
    }


def test_audio_separation_encode_stem_bytes_preserves_stereo_and_errors(monkeypatch):
    raw, mime = sep_codec.encode_stem_bytes(_stereo(400), 44100, fmt="wav")
    assert mime == "audio/wav"
    with wave.open(io.BytesIO(raw), "rb") as reader:
        assert reader.getnchannels() == 2
        assert reader.getframerate() == 44100
        assert reader.getnframes() == 400

    with pytest.raises(ValueError):
        sep_codec.encode_stem_bytes(_stereo(400), 44100, fmt="mp3")

    monkeypatch.setattr(audio_codec, "_try_import_soundfile", lambda: None)
    with pytest.raises(ValueError, match="soundfile"):
        sep_codec.encode_stem_bytes(_stereo(400), 44100, fmt="flac")
