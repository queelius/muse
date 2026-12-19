"""FasterWhisperModel runtime: mocked-dep tests."""
from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from muse.modalities._common.audio_decode import (
    AudioDecodeError,
    AudioDurationExceededError,
)


def _fake_info(language="en", duration=1.0):
    return SimpleNamespace(language=language, duration=duration)


def _fake_segment(id, start, end, text, words=None):
    return SimpleNamespace(id=id, start=start, end=end, text=text, words=words or [])


def _fake_av(
    *,
    stream_duration: int | None = 16000,
    stream_time_base: Fraction | None = Fraction(1, 16000),
    container_duration: int | None = None,
    frames: list[SimpleNamespace] | None = None,
    has_audio_stream: bool = True,
    open_error: Exception | None = None,
    decode_error: Exception | None = None,
):
    """Build a minimal PyAV stand-in with header duration and decoded frames."""
    if frames is None:
        frames = [SimpleNamespace(samples=16000, sample_rate=16000)]

    stream = SimpleNamespace(
        duration=stream_duration,
        time_base=stream_time_base,
        rate=16000,
    )
    container = MagicMock()
    container.streams = SimpleNamespace(audio=[stream] if has_audio_stream else [])
    container.duration = container_duration
    container.decode_calls = 0

    def _decode(_stream):
        container.decode_calls += 1
        if decode_error is not None:
            raise decode_error
        for frame in frames:
            yield frame

    container.decode.side_effect = _decode

    def _open(_path):
        if open_error is not None:
            raise open_error
        return container

    fake_mod = SimpleNamespace(open=MagicMock(side_effect=_open), time_base=1_000_000)
    return fake_mod, container


@pytest.fixture(autouse=True)
def _reset_module_sentinels():
    """Reset the module-top av/torch/WhisperModel sentinels between tests."""
    import muse.modalities.audio_transcription.runtimes.faster_whisper as mod
    orig = (mod.av, mod.torch, mod.WhisperModel)
    mod.av, _ = _fake_av()
    yield
    mod.av, mod.torch, mod.WhisperModel = orig


def test_transcribe_assembles_result_from_segments():
    import muse.modalities.audio_transcription.runtimes.faster_whisper as mod
    mod.torch = MagicMock(cuda=MagicMock(is_available=MagicMock(return_value=False)))
    mod.torch.backends = MagicMock(mps=None)
    fake_whisper = MagicMock()
    fake_whisper.transcribe.return_value = (
        iter([
            _fake_segment(0, 0.0, 1.0, "hello"),
            _fake_segment(1, 1.0, 2.0, "world"),
        ]),
        _fake_info("en", 2.0),
    )
    mod.WhisperModel = MagicMock(return_value=fake_whisper)

    m = mod.FasterWhisperModel(
        model_id="whisper-tiny", hf_repo="Systran/faster-whisper-tiny",
        local_dir="/fake/weights", device="cpu",
    )
    r = m.transcribe("/fake/audio.wav", task="transcribe")
    assert r.text == "hello world"
    assert r.language == "en"
    assert r.duration == 2.0
    assert r.task == "transcribe"
    assert len(r.segments) == 2
    assert r.segments[0].words is None


def test_word_timestamps_populates_segment_words():
    import muse.modalities.audio_transcription.runtimes.faster_whisper as mod
    mod.torch = MagicMock(cuda=MagicMock(is_available=MagicMock(return_value=False)))
    mod.torch.backends = MagicMock(mps=None)
    fake_whisper = MagicMock()
    fake_word = SimpleNamespace(word="hello", start=0.0, end=0.5)
    fake_whisper.transcribe.return_value = (
        iter([_fake_segment(0, 0.0, 1.0, "hello", words=[fake_word])]),
        _fake_info(),
    )
    mod.WhisperModel = MagicMock(return_value=fake_whisper)

    m = mod.FasterWhisperModel(
        model_id="whisper-tiny", hf_repo="x", local_dir="/fake", device="cpu",
    )
    r = m.transcribe("/fake/a.wav", word_timestamps=True)
    assert r.segments[0].words is not None
    assert r.segments[0].words[0].word == "hello"
    _, kw = fake_whisper.transcribe.call_args
    assert kw["word_timestamps"] is True


def test_task_translate_is_forwarded():
    import muse.modalities.audio_transcription.runtimes.faster_whisper as mod
    mod.torch = MagicMock(cuda=MagicMock(is_available=MagicMock(return_value=False)))
    mod.torch.backends = MagicMock(mps=None)
    fake_whisper = MagicMock()
    fake_whisper.transcribe.return_value = (iter([]), _fake_info("en", 0.0))
    mod.WhisperModel = MagicMock(return_value=fake_whisper)

    m = mod.FasterWhisperModel(
        model_id="whisper-tiny", hf_repo="x", local_dir="/fake", device="cpu",
    )
    m.transcribe("/fake/a.wav", task="translate")

    _, kw = fake_whisper.transcribe.call_args
    assert kw["task"] == "translate"


def test_device_auto_selects_cuda_when_available():
    import muse.modalities.audio_transcription.runtimes.faster_whisper as mod
    mod.torch = MagicMock(cuda=MagicMock(is_available=MagicMock(return_value=True)))
    mod.torch.backends = MagicMock(mps=None)
    captured_kwargs = {}

    def constructor(path, **kw):
        captured_kwargs.update(kw)
        return MagicMock()

    mod.WhisperModel = MagicMock(side_effect=constructor)

    mod.FasterWhisperModel(
        model_id="whisper-tiny", hf_repo="x", local_dir="/fake", device="auto",
    )
    assert captured_kwargs["device"] == "cuda"
    assert captured_kwargs["compute_type"] == "float16"


def test_device_cpu_uses_int8_compute_type():
    import muse.modalities.audio_transcription.runtimes.faster_whisper as mod
    mod.torch = MagicMock(cuda=MagicMock(is_available=MagicMock(return_value=False)))
    mod.torch.backends = MagicMock(mps=None)
    captured_kwargs = {}

    def constructor(path, **kw):
        captured_kwargs.update(kw)
        return MagicMock()

    mod.WhisperModel = MagicMock(side_effect=constructor)

    mod.FasterWhisperModel(
        model_id="whisper-tiny", hf_repo="x", local_dir="/fake", device="cpu",
    )
    assert captured_kwargs["device"] == "cpu"
    assert captured_kwargs["compute_type"] == "int8"


def test_indexed_cuda_uses_separate_ctranslate_device_index(monkeypatch):
    import muse.modalities.audio_transcription.runtimes.faster_whisper as mod

    monkeypatch.setattr(mod, "torch", MagicMock())
    monkeypatch.setattr(mod, "WhisperModel", MagicMock())
    mod.FasterWhisperModel(model_id="whisper", hf_repo="local", device="cuda:2")
    mod.WhisperModel.assert_called_once_with(
        "local", device="cuda", device_index=2, compute_type="float16",
    )


def test_raises_when_faster_whisper_not_installed(monkeypatch):
    """If faster_whisper import fails, constructor raises a clear error."""
    import muse.modalities.audio_transcription.runtimes.faster_whisper as mod
    mod.torch = MagicMock(cuda=MagicMock(is_available=MagicMock(return_value=False)))
    mod.torch.backends = MagicMock(mps=None)
    mod.WhisperModel = None
    monkeypatch.setattr(mod, "_ensure_deps", lambda: None)
    with pytest.raises(RuntimeError, match="faster-whisper is not installed"):
        mod.FasterWhisperModel(
            model_id="whisper-tiny", hf_repo="x", local_dir="/fake", device="cpu",
        )


def test_header_duration_exceeding_limit_rejects_before_decode(monkeypatch):
    import muse.modalities.audio_transcription.runtimes.faster_whisper as mod

    monkeypatch.setenv("MUSE_ASR_MAX_DURATION_SECONDS", "10")
    mod.av, container = _fake_av(
        stream_duration=16000 * 30,
        stream_time_base=Fraction(1, 16000),
    )
    mod.torch = MagicMock(cuda=MagicMock(is_available=MagicMock(return_value=False)))
    mod.torch.backends = MagicMock(mps=None)
    fake_whisper = MagicMock()
    mod.WhisperModel = MagicMock(return_value=fake_whisper)

    m = mod.FasterWhisperModel(model_id="whisper-tiny", hf_repo="x", device="cpu")
    with pytest.raises(AudioDurationExceededError) as exc_info:
        m.transcribe("/fake/long.opus")
    assert exc_info.value.maximum_seconds == 10.0
    assert exc_info.value.actual_seconds == pytest.approx(30.0)
    assert container.decode_calls == 0
    container.close.assert_called_once()
    fake_whisper.transcribe.assert_not_called()


def test_lying_header_overflow_aborts_frame_decode(monkeypatch):
    """A missing/lying container header cannot bypass the duration cap."""
    import muse.modalities.audio_transcription.runtimes.faster_whisper as mod

    monkeypatch.setenv("MUSE_ASR_MAX_DURATION_SECONDS", "5")
    yielded = []

    def _frame_gen():
        for i in range(100):
            yielded.append(i)
            yield SimpleNamespace(samples=16000 * 2, sample_rate=16000)

    mod.av, container = _fake_av(
        stream_duration=None,
        container_duration=None,
        frames=_frame_gen(),
    )
    mod.torch = MagicMock(cuda=MagicMock(is_available=MagicMock(return_value=False)))
    mod.torch.backends = MagicMock(mps=None)
    fake_whisper = MagicMock()
    mod.WhisperModel = MagicMock(return_value=fake_whisper)

    m = mod.FasterWhisperModel(model_id="whisper-tiny", hf_repo="x", device="cpu")
    with pytest.raises(AudioDurationExceededError):
        m.transcribe("/fake/lying.ogg")
    # Aborted on the 3rd 2-second frame (6s > 5s), never walked all 100 frames.
    assert len(yielded) == 3
    container.close.assert_called_once()
    fake_whisper.transcribe.assert_not_called()


@pytest.mark.parametrize("av_kwargs", [
    {"open_error": RuntimeError("invalid data")},
    {"has_audio_stream": False},
    {"frames": []},
    {"decode_error": RuntimeError("corrupt packet")},
])
def test_undecodable_audio_raises_audio_decode_error(av_kwargs):
    import muse.modalities.audio_transcription.runtimes.faster_whisper as mod

    mod.av, _ = _fake_av(**av_kwargs)
    mod.torch = MagicMock(cuda=MagicMock(is_available=MagicMock(return_value=False)))
    mod.torch.backends = MagicMock(mps=None)
    fake_whisper = MagicMock()
    mod.WhisperModel = MagicMock(return_value=fake_whisper)

    m = mod.FasterWhisperModel(model_id="whisper-tiny", hf_repo="x", device="cpu")
    with pytest.raises(AudioDecodeError):
        m.transcribe("/fake/bad.bin")
    fake_whisper.transcribe.assert_not_called()
