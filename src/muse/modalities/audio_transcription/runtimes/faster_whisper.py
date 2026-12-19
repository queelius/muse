"""FasterWhisperModel: generic runtime over any Systran CT2 Whisper repo.

One class serves any faster-whisper-format repo on HF. Pulled via the
HF resolver (muse.core.resolvers_hf): `muse pull
hf://Systran/faster-whisper-base` synthesizes a manifest pointing at
this class.

Deferred imports follow the muse pattern: torch and WhisperModel stay
as module-top sentinels (None) until _ensure_deps() lazy-imports them.
Tests patch the sentinels directly; _ensure_deps short-circuits on
non-None, so pre-populated mocks survive.
"""
from __future__ import annotations

import logging
import math
from typing import Any, Literal

from muse.core import config
from muse.core.runtime_helpers import select_device
from muse.modalities._common.audio_decode import (
    AudioDecodeError,
    AudioDecoderUnavailableError,
    AudioDurationExceededError,
)
from muse.modalities.audio_transcription import (
    Segment,
    TranscriptionResult,
    Word,
)


logger = logging.getLogger(__name__)

av: Any = None
torch: Any = None
WhisperModel: Any = None


def _max_duration_seconds() -> float:
    """Decoded-duration cap per request (MUSE_ASR_MAX_DURATION_SECONDS)."""
    return float(config.get_positive("limits.asr_max_duration_seconds"))


def _ensure_deps() -> None:
    global av, torch, WhisperModel
    if av is None:
        try:
            import av as _av
            av = _av
        except Exception as e:  # noqa: BLE001
            logger.debug("FasterWhisperModel PyAV unavailable: %s", e)
    if torch is None:
        try:
            import torch as _t
            torch = _t
        except Exception as e:  # noqa: BLE001
            logger.debug("FasterWhisperModel torch unavailable: %s", e)
    if WhisperModel is None:
        try:
            from faster_whisper import WhisperModel as _w
            WhisperModel = _w
        except Exception as e:  # noqa: BLE001
            logger.debug("FasterWhisperModel faster-whisper unavailable: %s", e)


def _check_audio_duration(audio_path: str, max_duration_seconds: float) -> None:
    """Bound decoded audio duration via PyAV without importing torch/TorchCodec.

    Checks container/stream duration headers first for O(1) rejection, then
    walks decoded audio frames in O(1) memory so missing or lying headers
    cannot bypass ``limits.asr_max_duration_seconds``.
    """
    if max_duration_seconds <= 0:
        raise ValueError("max_duration_seconds must be positive")
    _ensure_deps()
    if av is None:
        raise AudioDecoderUnavailableError(
            "PyAV (av) is not installed; run `muse pull` or "
            "install `faster-whisper` into this venv"
        )
    try:
        container = av.open(audio_path)
    except Exception as exc:  # noqa: BLE001
        raise AudioDecodeError("audio decoder could not open input") from exc

    try:
        audio_streams = getattr(getattr(container, "streams", None), "audio", None) or ()
        if not audio_streams:
            raise AudioDecodeError("audio file contains no audio streams")
        stream = audio_streams[0]
        stream_rate = getattr(stream, "rate", None)
        header_tolerance = 1.0 / float(stream_rate) if stream_rate and stream_rate > 0 else 1.0 / 16000.0

        header_seconds: float | None = None
        if getattr(stream, "duration", None) is not None and getattr(stream, "time_base", None) is not None:
            val = float(stream.duration * stream.time_base)
            if math.isfinite(val) and val >= 0:
                header_seconds = val
        if header_seconds is None and getattr(container, "duration", None) is not None:
            raw_tb = getattr(av, "time_base", None)
            time_base = float(raw_tb) if isinstance(raw_tb, (int, float)) and raw_tb > 0 else 1_000_000.0
            val = float(container.duration) / time_base
            if math.isfinite(val) and val >= 0:
                header_seconds = val
        if header_seconds is not None and header_seconds > max_duration_seconds + header_tolerance:
            raise AudioDurationExceededError(
                maximum_seconds=max_duration_seconds,
                actual_seconds=header_seconds,
            )

        decoded_seconds = 0.0
        saw_samples = False
        try:
            for frame in container.decode(stream):
                samples = int(getattr(frame, "samples", 0) or 0)
                if samples <= 0:
                    continue
                rate = getattr(frame, "sample_rate", None) or stream_rate
                if not rate or rate <= 0:
                    raise AudioDecodeError("audio frame has invalid sample rate")
                saw_samples = True
                decoded_seconds += samples / float(rate)
                if decoded_seconds > max_duration_seconds + 1.0 / float(rate):
                    raise AudioDurationExceededError(
                        maximum_seconds=max_duration_seconds,
                        actual_seconds=decoded_seconds,
                    )
        except (AudioDurationExceededError, AudioDecodeError):
            raise
        except Exception as exc:  # noqa: BLE001
            raise AudioDecodeError("audio decoder failed while reading input") from exc

        if not saw_samples:
            raise AudioDecodeError("audio decoder returned no samples")
    finally:
        close = getattr(container, "close", None)
        if callable(close):
            close()


class FasterWhisperModel:
    """Generic faster-whisper runtime."""

    model_id: str

    def __init__(
        self,
        *,
        model_id: str,
        hf_repo: str,
        local_dir: str | None = None,
        device: str = "auto",
        compute_type: str | None = None,
        beam_size: int = 5,
        **_: Any,
    ) -> None:
        _ensure_deps()
        if WhisperModel is None:
            raise RuntimeError(
                "faster-whisper is not installed; run `muse pull` or "
                "install `faster-whisper` into this venv"
            )
        self.model_id = model_id
        self._device = select_device(device, torch_module=torch)
        device_type, _, index = self._device.partition(":")
        if compute_type is None:
            compute_type = "float16" if device_type == "cuda" else "int8"
        src = local_dir or hf_repo
        logger.info(
            "loading faster-whisper from %s (device=%s, compute_type=%s)",
            src, self._device, compute_type,
        )
        self._model = WhisperModel(
            src, device=device_type, device_index=int(index) if index else 0,
            compute_type=compute_type,
        )
        self._beam_size = beam_size

    def transcribe(
        self,
        audio_path: str,
        *,
        task: Literal["transcribe", "translate"] = "transcribe",
        language: str | None = None,
        prompt: str | None = None,
        temperature: float = 0.0,
        word_timestamps: bool = False,
        vad_filter: bool = False,
        **_: Any,
    ) -> TranscriptionResult:
        _check_audio_duration(audio_path, _max_duration_seconds())
        segments_iter, info = self._model.transcribe(
            audio_path,
            task=task,
            language=language,
            initial_prompt=prompt,
            temperature=temperature,
            word_timestamps=word_timestamps,
            vad_filter=vad_filter,
            beam_size=self._beam_size,
        )
        segments: list[Segment] = []
        for i, s in enumerate(segments_iter):
            words: list[Word] | None = None
            raw_words = getattr(s, "words", None) or []
            if raw_words:
                words = [Word(word=w.word, start=w.start, end=w.end) for w in raw_words]
            segments.append(Segment(
                id=i, start=s.start, end=s.end, text=s.text.strip(),
                words=words,
            ))
        return TranscriptionResult(
            text=" ".join(s.text for s in segments).strip(),
            language=info.language,
            duration=info.duration,
            segments=segments,
            task=task,
        )


