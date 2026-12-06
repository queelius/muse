"""Unit tests for the ``audio/separation`` modality (protocol, codec, routes, runtime, client)."""
from __future__ import annotations

import base64
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from muse.core.registry import ModalityRegistry
from muse.core.server import create_app
from muse.modalities import audio_separation
from muse.modalities._common.audio_codec import pcm16_wav_bytes
from muse.modalities.audio_separation.client import AudioSeparationClient
from muse.modalities.audio_separation.protocol import (
    AudioSeparationModel,
    SeparationOptions,
    SeparationResult,
)
from muse.modalities.audio_separation.runtimes import demucs as demucs_mod


def _make_wav_bytes(seconds: float = 0.25, sr: int = 16000) -> bytes:
    n = int(seconds * sr)
    t = np.linspace(0.0, seconds, n, endpoint=False, dtype=np.float32)
    tone = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    return pcm16_wav_bytes(tone, sr)


class FakeSeparationModel:
    model_id = "fake-demucs"

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def separate(
        self,
        audio: Any,
        sample_rate: int,
        options: SeparationOptions | None = None,
    ) -> SeparationResult:
        opts = options or SeparationOptions()
        self.calls.append({"shape": np.asarray(audio).shape, "sr": sample_rate, "options": opts})
        n = np.asarray(audio).shape[0]
        base = {
            "drums": np.full((n, 2), 0.1, dtype=np.float32),
            "bass": np.full((n, 2), 0.2, dtype=np.float32),
            "other": np.full((n, 2), 0.05, dtype=np.float32),
            "vocals": np.full((n, 2), 0.4, dtype=np.float32),
        }
        if opts.stems:
            out: dict[str, Any] = {}
            for s in opts.stems:
                if s in base:
                    out[s] = base[s]
                elif s == "instrumental":
                    out["instrumental"] = base["drums"] + base["bass"] + base["other"]
                else:
                    raise ValueError(f"unknown stem {s!r}")
        else:
            out = base
        return SeparationResult(
            stems=out,
            sample_rate=44100,
            available_stems=list(base.keys()),
            duration_seconds=float(n) / float(sample_rate),
            model_id=self.model_id,
            elapsed_ms=15,
            metadata={"device": "cpu"},
        )


def _make_client(model: FakeSeparationModel) -> TestClient:
    reg = ModalityRegistry()
    reg.register(audio_separation.MODALITY, model)
    app = create_app(
        registry=reg,
        routers={audio_separation.MODALITY: audio_separation.build_router(reg)},
    )
    return TestClient(app)


def test_modality_exports_and_protocol() -> None:
    assert audio_separation.MODALITY == "audio/separation"
    assert audio_separation.MODEL_OPTIONAL_PATHS == ("/v1/audio/separate",)
    route = audio_separation.DISCOVERY["routes"][0]
    assert route["path"] == "/v1/audio/separate"
    assert route["file_fields"] == ["file"]
    fake = FakeSeparationModel()
    assert isinstance(fake, AudioSeparationModel)
    probe = audio_separation.PROBE_DEFAULTS["call"](fake)
    assert probe["returned_stems"] == ["vocals"]


def test_route_separate_json_audio_and_validation() -> None:
    fake = FakeSeparationModel()
    client = _make_client(fake)
    wav = _make_wav_bytes()

    # JSON response with vocals + instrumental
    r = client.post(
        "/v1/audio/separate",
        files={"file": ("clip.wav", wav, "audio/wav")},
        data={"stems": "vocals, instrumental", "shifts": "2", "overlap": "0.3"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "audio.separation"
    assert body["model"] == "fake-demucs"
    assert [s["name"] for s in body["stems"]] == ["vocals", "instrumental"]
    for item in body["stems"]:
        raw = base64.b64decode(item["b64_audio"])
        assert raw.startswith(b"RIFF")
    assert fake.calls[0]["options"].shifts == 2

    # Raw audio response for single stem
    r_raw = client.post(
        "/v1/audio/separate",
        files={"file": ("clip.wav", wav, "audio/wav")},
        data={"stems": "vocals", "response_format": "audio"},
    )
    assert r_raw.status_code == 200
    assert r_raw.headers["content-type"] == "audio/wav"
    assert r_raw.content.startswith(b"RIFF")

    # response_format="audio" without exactly 1 stem -> 400
    r_bad = client.post(
        "/v1/audio/separate",
        files={"file": ("clip.wav", wav, "audio/wav")},
        data={"response_format": "audio"},
    )
    assert r_bad.status_code == 400
    assert r_bad.json()["error"]["code"] == "invalid_parameter"

    # Unknown stem -> 400
    r_unknown = client.post(
        "/v1/audio/separate",
        files={"file": ("clip.wav", wav, "audio/wav")},
        data={"stems": "kazoo"},
    )
    assert r_unknown.status_code == 400


def test_demucs_runtime_resampling_and_complement_mix(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = np.asarray(arr, dtype=np.float32)

        def to(self, *args: Any, **kwargs: Any) -> "_FakeTensor":
            return self

        def detach(self) -> "_FakeTensor":
            return self

        def numpy(self) -> np.ndarray:
            return self.arr

        def mean(self, dim: int | None = None) -> Any:
            if dim is None:
                return float(self.arr.mean())
            return _FakeTensor(self.arr.mean(axis=dim))

        def std(self) -> float:
            return float(self.arr.std())

        def __sub__(self, other: float) -> "_FakeTensor":
            return _FakeTensor(self.arr - other)

        def __add__(self, other: float) -> "_FakeTensor":
            return _FakeTensor(self.arr + other)

        def __mul__(self, other: float) -> "_FakeTensor":
            return _FakeTensor(self.arr * other)

        def __truediv__(self, other: float) -> "_FakeTensor":
            return _FakeTensor(self.arr / other)

        def __getitem__(self, idx: Any) -> "_FakeTensor":
            return _FakeTensor(self.arr[idx])

    class _FakeDemucs:
        samplerate = 44100
        audio_channels = 2
        sources = ["drums", "bass", "other", "vocals"]

        def to(self, device: str) -> "_FakeDemucs":
            return self

        def eval(self) -> "_FakeDemucs":
            return self

    def _fake_apply(model: Any, mix: _FakeTensor, **kwargs: Any) -> _FakeTensor:
        b, c, t = mix.arr.shape
        out = np.zeros((b, 4, c, t), dtype=np.float32)
        # Split evenly across 4 stems so sum recovers mixture.
        for i in range(4):
            out[:, i, :, :] = mix.arr * 0.25
        return _FakeTensor(out)

    fake_torch = SimpleNamespace(
        float32="float32",
        cuda=SimpleNamespace(is_available=lambda: False),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
        from_numpy=lambda arr: _FakeTensor(arr),
        inference_mode=lambda: nullcontext(),
    )
    from scipy import signal as real_signal

    monkeypatch.setattr(demucs_mod, "torch", fake_torch)
    monkeypatch.setattr(demucs_mod, "np", np)
    monkeypatch.setattr(demucs_mod, "scipy_signal", real_signal)
    monkeypatch.setattr(demucs_mod, "demucs_get_model", lambda name: _FakeDemucs())
    monkeypatch.setattr(demucs_mod, "demucs_apply_model", _fake_apply)

    model = demucs_mod.DemucsSeparationModel(demucs_model="htdemucs", device="auto")
    # Pass mono 22050 Hz audio -> should upsample to 44100 Hz stereo
    mono_22k = 0.2 * np.sin(np.linspace(0, 10, 2205, dtype=np.float32))
    res = model.separate(
        mono_22k,
        22050,
        SeparationOptions(stems=("vocals", "instrumental", "no_drums")),
    )
    assert res.sample_rate == 44100
    assert set(res.stems.keys()) == {"vocals", "instrumental", "no_drums"}
    assert res.stems["vocals"].shape == (4410, 2)
    assert res.stems["instrumental"].shape == (4410, 2)


def test_separation_client(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    def _fake_post(url: str, *, files: dict[str, Any], data: dict[str, Any], timeout: float) -> Any:
        calls.append({"url": url, "data": data})
        resp = MagicMock()
        resp.json.return_value = {
            "stems": [{"name": "vocals", "b64_audio": base64.b64encode(b"RIFFwav").decode()}]
        }
        return resp

    monkeypatch.setattr("muse.modalities.audio_separation.client.requests.post", _fake_post)
    cli = AudioSeparationClient("http://127.0.0.1:8000")
    stems = cli.separate_to_bytes(b"wav", stems=["vocals"])
    assert stems == {"vocals": b"RIFFwav"}
    assert calls[0]["url"] == "http://127.0.0.1:8000/v1/audio/separate"
    assert calls[0]["data"]["stems"] == "vocals"
