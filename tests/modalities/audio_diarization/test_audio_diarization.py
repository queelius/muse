"""Unit tests for the ``audio/diarization`` modality (protocol, codec, routes, runtime, client)."""
from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from muse.core.registry import ModalityRegistry
from muse.core.server import create_app
from muse.modalities import audio_diarization
from muse.modalities._common.audio_codec import pcm16_wav_bytes
from muse.modalities.audio_diarization.client import AudioDiarizationClient
from muse.modalities.audio_diarization.protocol import (
    AudioDiarizationModel,
    DiarizationOptions,
    DiarizationResult,
    SpeakerSegment,
)
from muse.modalities.audio_diarization.runtimes import wavlm_vad as wavlm_mod


def _make_wav_bytes(seconds: float = 0.5, sr: int = 16000) -> bytes:
    n = int(seconds * sr)
    t = np.linspace(0.0, seconds, n, endpoint=False, dtype=np.float32)
    tone = 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
    return pcm16_wav_bytes(tone, sr)


class FakeDiarizationModel:
    model_id = "fake-wavlm-diarize"

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def diarize(
        self,
        audio: Any,
        sample_rate: int,
        options: DiarizationOptions | None = None,
    ) -> DiarizationResult:
        opts = options or DiarizationOptions()
        self.calls.append({"shape": np.asarray(audio).shape, "sr": sample_rate, "options": opts})
        dur = float(np.asarray(audio).shape[0]) / float(sample_rate)
        return DiarizationResult(
            segments=[
                SpeakerSegment("SPEAKER_00", 0.0, dur / 2.0),
                SpeakerSegment("SPEAKER_01", dur / 2.0, dur),
            ],
            speakers=["SPEAKER_00", "SPEAKER_01"],
            duration_seconds=dur,
            model_id=self.model_id,
            elapsed_ms=21,
            metadata={"device": "cpu", "vad_segments": 2},
        )


def _make_client(model: FakeDiarizationModel) -> TestClient:
    reg = ModalityRegistry()
    reg.register(audio_diarization.MODALITY, model)
    app = create_app(
        registry=reg,
        routers={audio_diarization.MODALITY: audio_diarization.build_router(reg)},
    )
    return TestClient(app)


def test_modality_exports_and_protocol() -> None:
    assert audio_diarization.MODALITY == "audio/diarization"
    assert audio_diarization.MODEL_OPTIONAL_PATHS == ("/v1/audio/diarize",)
    route = audio_diarization.DISCOVERY["routes"][0]
    assert route["path"] == "/v1/audio/diarize"
    assert route["file_fields"] == ["file"]
    fake = FakeDiarizationModel()
    assert isinstance(fake, AudioDiarizationModel)
    probe = audio_diarization.PROBE_DEFAULTS["call"](fake)
    assert probe["num_speakers"] == 2


def test_route_diarize_and_validation() -> None:
    fake = FakeDiarizationModel()
    client = _make_client(fake)
    wav = _make_wav_bytes(1.0)

    r = client.post(
        "/v1/audio/diarize",
        files={"file": ("meeting.wav", wav, "audio/wav")},
        data={"num_speakers": "2", "merge_gap_seconds": "0.4"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "audio.diarization"
    assert body["model"] == "fake-wavlm-diarize"
    assert body["num_speakers"] == 2
    assert body["speakers"] == ["SPEAKER_00", "SPEAKER_01"]
    assert len(body["segments"]) == 2
    assert body["segments"][0]["duration"] == 0.5
    assert fake.calls[0]["options"].num_speakers == 2

    # Invalid speaker bounds
    r_bad = client.post(
        "/v1/audio/diarize",
        files={"file": ("meeting.wav", wav, "audio/wav")},
        data={"min_speakers": "5", "max_speakers": "2"},
    )
    assert r_bad.status_code == 400
    assert r_bad.json()["error"]["code"] == "invalid_parameter"


def test_wavlm_runtime_clustering_and_chronological_relabel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = np.asarray(arr, dtype=np.float32)

        def to(self, *args: Any, **kwargs: Any) -> "_FakeTensor":
            return self

        def detach(self) -> "_FakeTensor":
            return self

        def numpy(self) -> np.ndarray:
            return self.arr

        def __getitem__(self, idx: Any) -> "_FakeTensor":
            return _FakeTensor(self.arr[idx])

    class _FakeFE:
        @staticmethod
        def from_pretrained(src: str, local_files_only: bool = False) -> "_FakeFE":
            return _FakeFE()

        def __call__(self, seg: np.ndarray, **kwargs: Any) -> dict[str, _FakeTensor]:
            # Encode mean amplitude into input tensor so fake encoder distinguishes 2 speakers.
            return {"input_values": _FakeTensor(seg)}

    class _FakeEncoder:
        @staticmethod
        def from_pretrained(src: str, local_files_only: bool = False) -> "_FakeEncoder":
            return _FakeEncoder()

        def to(self, device: str) -> "_FakeEncoder":
            return self

        def eval(self) -> "_FakeEncoder":
            return self

        def __call__(self, input_values: _FakeTensor) -> Any:
            # Speaker A has positive DC offset -> [1, 0, 0, 0]; Speaker B negative -> [0, 1, 0, 0]
            if float(input_values.arr.mean()) >= 0.0:
                vec = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
            else:
                vec = np.array([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
            return SimpleNamespace(embeddings=_FakeTensor(vec))

    def _fake_vad_ts(wav_t: Any, vad: Any, **kwargs: Any) -> list[dict[str, float]]:
        return [
            {"start": 0.0, "end": 0.9},
            {"start": 1.1, "end": 1.9},
            {"start": 2.1, "end": 3.0},
            {"start": 3.2, "end": 4.0},
        ]

    from scipy import signal as real_signal
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import silhouette_score

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
        from_numpy=lambda arr: _FakeTensor(arr),
        inference_mode=lambda: nullcontext(),
    )

    monkeypatch.setattr(wavlm_mod, "torch", fake_torch)
    monkeypatch.setattr(wavlm_mod, "np", np)
    monkeypatch.setattr(wavlm_mod, "scipy_signal", real_signal)
    monkeypatch.setattr(wavlm_mod, "AutoFeatureExtractor", _FakeFE)
    monkeypatch.setattr(wavlm_mod, "AutoModelForAudioXVector", _FakeEncoder)
    monkeypatch.setattr(wavlm_mod, "silero_load_vad", lambda: object())
    monkeypatch.setattr(wavlm_mod, "silero_get_speech_timestamps", _fake_vad_ts)
    monkeypatch.setattr(wavlm_mod, "AgglomerativeClustering", AgglomerativeClustering)
    monkeypatch.setattr(wavlm_mod, "silhouette_score", silhouette_score)

    model = wavlm_mod.WavlmDiarizationModel(
        hf_repo="microsoft/wavlm-base-plus-sv",
        device="auto",
    )

    # 4 seconds: [0..2s] positive (Speaker A), [2..4s] negative (Speaker B)
    sr = 16000
    wav = np.zeros(4 * sr, dtype=np.float32)
    wav[: 2 * sr] = 0.3
    wav[2 * sr :] = -0.3

    res = model.diarize(wav, sr, DiarizationOptions(min_speakers=1, max_speakers=4, merge_gap_seconds=0.4))
    assert res.speakers == ["SPEAKER_00", "SPEAKER_01"]
    # Adjacent same-speaker spans within 0.4s merged: [0.0..1.9] SPEAKER_00, [2.1..4.0] SPEAKER_01
    assert len(res.segments) == 2
    assert res.segments[0].speaker == "SPEAKER_00"
    assert res.segments[1].speaker == "SPEAKER_01"
    assert res.segments[0].start == pytest.approx(0.0)
    assert res.segments[0].end == pytest.approx(1.9)
    assert res.segments[1].start == pytest.approx(2.1)
    assert res.segments[1].end == pytest.approx(4.0)


def test_diarization_client(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    def _fake_post(url: str, *, files: dict[str, Any], data: dict[str, Any], timeout: float) -> Any:
        calls.append({"url": url, "data": data})
        resp = MagicMock()
        resp.json.return_value = {"num_speakers": 2, "speakers": ["SPEAKER_00", "SPEAKER_01"], "segments": []}
        return resp

    monkeypatch.setattr("muse.modalities.audio_diarization.client.requests.post", _fake_post)
    cli = AudioDiarizationClient("http://127.0.0.1:8000")
    out = cli.diarize(b"wav", num_speakers=2)
    assert out["num_speakers"] == 2
    assert calls[0]["url"] == "http://127.0.0.1:8000/v1/audio/diarize"
    assert calls[0]["data"]["num_speakers"] == "2"
