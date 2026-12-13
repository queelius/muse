"""Route tests for /v1/audio/transcriptions and /v1/audio/translations."""
import io
import json
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from muse.core.registry import ModalityRegistry
from muse.core.server import create_app
from muse.modalities.audio_transcription import (
    MODALITY,
    Segment,
    TranscriptionResult,
    build_router,
)


def _make_client(backend) -> TestClient:
    backend.model_id = "whisper-tiny"
    reg = ModalityRegistry()
    reg.register(MODALITY, backend, manifest={"model_id": "whisper-tiny"})
    app = create_app(registry=reg, routers={MODALITY: build_router(reg)})
    return TestClient(app, raise_server_exceptions=False)


def _fake_result(task="transcribe", language="en"):
    return TranscriptionResult(
        text="hello world",
        language=language, duration=1.0, task=task,
        segments=[Segment(id=0, start=0.0, end=1.0, text="hello world", words=None)],
    )


def test_transcriptions_returns_json_by_default():
    backend = MagicMock()
    backend.model_id = "whisper-tiny"
    backend.transcribe.return_value = _fake_result()
    client = _make_client(backend)

    r = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("a.wav", b"FAKEWAV", "audio/wav")},
        data={"model": "whisper-tiny"},
    )
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/json")
    assert r.json() == {"text": "hello world"}

    # Backend invoked with task=transcribe by default
    _, kwargs = backend.transcribe.call_args
    assert kwargs["task"] == "transcribe"


def test_large_recording_reaches_decoder_in_order_without_whole_file_read(monkeypatch):
    from pathlib import Path
    from starlette.datastructures import UploadFile

    reads = []
    read = UploadFile.read

    async def record(upload, size=-1):
        reads.append(size)
        return await read(upload, size)

    monkeypatch.setattr(UploadFile, "read", record)
    data = bytes(range(256)) * (10 * 1024) + b"end"
    paths = []

    def transcribe(path, **kwargs):
        paths.append(Path(path))
        assert paths[0].read_bytes() == data
        assert paths[0].suffix == ".flac"
        return _fake_result()

    backend = MagicMock()
    backend.transcribe.side_effect = transcribe
    response = _make_client(backend).post(
        "/v1/audio/transcriptions", files={"file": ("a.flac", data, "audio/flac")},
        data={"model": "whisper-tiny"},
    )
    assert response.status_code == 200
    assert reads and all(0 < size <= 1024**2 for size in reads)
    assert not paths[0].exists()


def test_translations_forces_task_translate_and_drops_language():
    backend = MagicMock()
    backend.transcribe.return_value = _fake_result(task="translate", language="en")
    client = _make_client(backend)

    r = client.post(
        "/v1/audio/translations",
        files={"file": ("a.wav", b"FAKEWAV", "audio/wav")},
        data={"model": "whisper-tiny", "language": "fr"},  # language is ignored
    )
    assert r.status_code == 200

    _, kwargs = backend.transcribe.call_args
    assert kwargs["task"] == "translate"
    assert kwargs["language"] is None, "language must be dropped on translations"


def test_response_format_srt():
    backend = MagicMock()
    backend.transcribe.return_value = _fake_result()
    client = _make_client(backend)

    r = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("a.wav", b"FAKEWAV", "audio/wav")},
        data={"model": "whisper-tiny", "response_format": "srt"},
    )
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/x-subrip")
    assert "1\n00:00:00,000 --> 00:00:01,000\nhello world" in r.text


def test_response_format_verbose_json_without_words():
    backend = MagicMock()
    backend.transcribe.return_value = _fake_result()
    client = _make_client(backend)

    r = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("a.wav", b"FAKEWAV", "audio/wav")},
        data={"model": "whisper-tiny", "response_format": "verbose_json"},
    )
    d = r.json()
    assert d["language"] == "en"
    assert d["task"] == "transcribe"
    assert "words" not in d


def test_word_timestamps_flag_flows_to_backend():
    backend = MagicMock()
    backend.transcribe.return_value = _fake_result()
    client = _make_client(backend)

    r = client.post(
        "/v1/audio/transcriptions",
        files=[
            ("file", ("a.wav", b"FAKEWAV", "audio/wav")),
            ("model", (None, "whisper-tiny", "text/plain")),
            ("timestamp_granularities[]", (None, "word", "text/plain")),
        ],
    )
    assert r.status_code == 200
    _, kwargs = backend.transcribe.call_args
    assert kwargs["word_timestamps"] is True


def test_vad_filter_flows_to_backend():
    backend = MagicMock()
    backend.transcribe.return_value = _fake_result()
    client = _make_client(backend)

    r = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("a.wav", b"FAKEWAV", "audio/wav")},
        data={"model": "whisper-tiny", "vad_filter": "true"},
    )
    assert r.status_code == 200
    _, kwargs = backend.transcribe.call_args
    assert kwargs["vad_filter"] is True


def test_unknown_response_format_returns_400_envelope():
    backend = MagicMock()
    backend.transcribe.return_value = _fake_result()
    client = _make_client(backend)

    r = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("a.wav", b"FAKEWAV", "audio/wav")},
        data={"model": "whisper-tiny", "response_format": "xml"},
    )
    assert r.status_code == 400
    body = r.json()
    assert "error" in body
    assert "detail" not in body
    assert body["error"]["code"] == "invalid_parameter"


def test_unknown_model_returns_404_envelope():
    backend = MagicMock()
    backend.transcribe.return_value = _fake_result()
    client = _make_client(backend)

    r = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("a.wav", b"FAKEWAV", "audio/wav")},
        data={"model": "no-such-model"},
    )
    assert r.status_code == 404
    body = r.json()
    assert body["error"]["code"] == "model_not_found"


def test_empty_file_returns_400_envelope():
    backend = MagicMock()
    backend.transcribe.return_value = _fake_result()
    client = _make_client(backend)

    r = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("a.wav", b"", "audio/wav")},
        data={"model": "whisper-tiny"},
    )
    assert r.status_code == 400
    body = r.json()
    assert body["error"]["code"] == "invalid_parameter"


def test_payload_too_large_returns_413_envelope(monkeypatch):
    """File exceeding MUSE_ASR_MAX_MB returns the 413 envelope.

    Shrink the byte cap so a tiny file overflows without reading 100 MB.
    """
    from muse.modalities.audio_transcription import routes as routes_mod
    monkeypatch.setattr(routes_mod, "_max_upload_bytes", lambda: 4)
    backend = MagicMock()
    backend.transcribe.return_value = _fake_result()
    client = _make_client(backend)

    r = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("a.wav", b"anything", "audio/wav")},
        data={"model": "whisper-tiny"},
    )
    assert r.status_code == 413
    body = r.json()
    assert "error" in body
    assert "detail" not in body
    assert body["error"]["code"] == "payload_too_large"


def test_zero_upload_cap_falls_back_to_default(monkeypatch):
    """R7: MUSE_ASR_MAX_MB=0 is invalid and falls back to the default
    instead of rejecting every upload with 413."""
    monkeypatch.setenv("MUSE_ASR_MAX_MB", "0")
    backend = MagicMock()
    backend.transcribe.return_value = _fake_result()
    r = _make_client(backend).post(
        "/v1/audio/transcriptions",
        files={"file": ("a.wav", b"anything", "audio/wav")},
        data={"model": "whisper-tiny"},
    )
    assert r.status_code == 200


def test_backend_decoder_error_returns_415_envelope():
    """A backend exception matching the decoder-error pattern returns 415.

    The substring gate in routes.py must catch PyAV/ffmpeg decode
    failures but re-raise unrelated RuntimeErrors cleanly.
    """
    backend = MagicMock()
    backend.model_id = "whisper-tiny"
    backend.transcribe.side_effect = RuntimeError(
        "PyAV InvalidDataError: invalid data found when processing input"
    )
    client = _make_client(backend)

    r = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("a.wav", b"NOT_REAL_AUDIO", "audio/wav")},
        data={"model": "whisper-tiny"},
    )
    assert r.status_code == 415
    body = r.json()
    assert body["error"]["code"] == "unsupported_media_type"
    # The raw backend exception text is logged, not echoed to the client.
    assert "invalid data found" not in body["error"]["message"]


def test_backend_unrelated_error_re_raised_not_as_415():
    """A non-decoder RuntimeError must NOT be silently wrapped as 415."""
    backend = MagicMock()
    backend.model_id = "whisper-tiny"
    backend.transcribe.side_effect = RuntimeError("GPU out of memory")
    client = _make_client(backend)

    r = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("a.wav", b"FAKEWAV", "audio/wav")},
        data={"model": "whisper-tiny"},
    )
    # Expect a 500 (unhandled) or something NOT 415, because "GPU out of
    # memory" is not a decode failure.
    assert r.status_code != 415, (
        f"non-decoder RuntimeError must not be masked as 415; "
        f"body={r.text}"
    )


@pytest.mark.parametrize('path,fields,code', [
    ('transcriptions', {'timestamp_granularities[]': 'word'}, 'word_timestamps_not_supported'),
    ('transcriptions', {'response_format': 'verbose_json'}, 'segment_timestamps_not_supported'),
    ('transcriptions', {'response_format': 'srt'}, 'segment_timestamps_not_supported'),
    ('transcriptions', {'response_format': 'vtt'}, 'segment_timestamps_not_supported'),
    ('translations', {}, 'translation_not_supported'),
])
def test_transcript_only_capability_gates(path, fields, code):
    backend = MagicMock(model_id='qwen')
    reg = ModalityRegistry()
    reg.register(MODALITY, backend, manifest={'model_id': 'qwen', 'capabilities': {
        'supports_word_timestamps': False, 'supports_segment_timestamps': False,
        'supports_translation': False,
    }})
    app = create_app(registry=reg, routers={MODALITY: build_router(reg)})
    client = TestClient(app, raise_server_exceptions=False)
    r = client.post('/v1/audio/' + path, files={'file': ('a.wav', b'audio', 'audio/wav')},
                    data={'model': 'qwen', **fields})
    assert r.status_code == 400
    assert r.json()['error']['code'] == code
    if code == 'word_timestamps_not_supported':
        assert '/v1/audio/alignments' in r.json()['error']['message']
    backend.transcribe.assert_not_called()


@pytest.mark.parametrize('error,expected_status,code', [
    ('decode', 415, 'unsupported_media_type'),
    ('duration', 413, 'payload_too_large'),
])
def test_qwen_decoder_failures_keep_error_envelope(error, expected_status, code):
    from muse.modalities._common.audio_decode import (
        AudioDecodeError, AudioDurationExceededError,
    )
    backend = MagicMock()
    backend.transcribe.side_effect = (
        AudioDecodeError('invalid audio') if error == 'decode'
        else AudioDurationExceededError(maximum_seconds=300)
    )
    r = _make_client(backend).post(
        '/v1/audio/transcriptions', files={'file': ('a.wav', b'audio', 'audio/wav')},
        data={'model': 'whisper-tiny'},
    )
    assert r.status_code == expected_status
    assert r.json()['error']['code'] == code


@pytest.mark.parametrize("typed", [True, False])
def test_invalid_language_only_maps_typed_error(typed):
    from muse.modalities.audio_transcription.protocol import InvalidLanguageError
    backend = MagicMock()
    error = InvalidLanguageError if typed else ValueError
    backend.transcribe.side_effect = error("unsupported language")
    response = _make_client(backend).post(
        "/v1/audio/transcriptions", data={"model": "whisper-tiny", "language": "klingon"},
        files={"file": ("a.wav", b"FAKEWAV", "audio/wav")},
    )
    assert response.status_code == (400 if typed else 500)
    if typed:
        assert response.json()["error"]["code"] == "invalid_language"


def test_missing_decoder_dependency_is_a_500_not_a_415():
    """I2: Qwen3-ASR's "TorchCodec audio decoder is unavailable" error is a
    broken venv (500), not an unsupported upload (415)."""
    backend = MagicMock()
    backend.transcribe.side_effect = RuntimeError(
        "TorchCodec audio decoder is unavailable; run `muse pull` and "
        "ensure FFmpeg shared libraries are installed"
    )
    r = _make_client(backend).post(
        '/v1/audio/transcriptions', files={'file': ('a.wav', b'audio', 'audio/wav')},
        data={'model': 'whisper-tiny'},
    )
    assert r.status_code == 500
