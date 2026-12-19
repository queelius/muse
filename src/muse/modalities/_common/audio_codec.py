"""Shared audio encoding table (WAV, FLAC, Opus, MP3) for audio modalities.

Audio is float32 in [-1, 1] at the protocol boundary: `(samples,)` mono or
`(samples, channels)` interleaved frames.
"""
from __future__ import annotations

import io
import shutil
import subprocess
import tempfile
import wave
from collections.abc import Callable, Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from muse.core.venv import run_owned_command


class AudioFormatError(ValueError):
    """Raised when audio data cannot be encoded to the requested format."""


class FfmpegUnavailableError(AudioFormatError):
    """ffmpeg is not on PATH, so the format cannot be produced here."""


class UnsupportedFormatError(AudioFormatError):
    """Raised when a format is unknown or requires optional deps that aren't installed."""


_FFMPEG_TIMEOUT_SECONDS = 60.0
_OPUS_OUTPUT_SLACK_BYTES = 1024 * 1024
_WAV_BLOCK_FRAMES = 64 * 1024


def normalize_audio_shape(audio: np.ndarray, channels: int) -> np.ndarray:
    """Validate and normalize waveform shape for `channels`.

    Returns `(samples,)` for mono (`channels == 1`, squeezing `(samples, 1)`)
    or `(samples, channels)` for multi-channel. Raises ValueError on mismatch.
    """
    if channels == 1:
        if audio.ndim == 1:
            return audio
        if audio.ndim == 2 and audio.shape[1] == 1:
            return audio[:, 0]
        raise ValueError(
            f"audio shape {audio.shape} incompatible with channels=1"
        )
    if audio.ndim == 1:
        raise ValueError(
            f"audio is 1-D but channels={channels}; cannot demux"
        )
    if audio.shape[1] != channels:
        raise ValueError(
            f"audio shape {audio.shape} incompatible with channels={channels}"
        )
    return audio


def float_to_pcm16(audio: np.ndarray) -> np.ndarray:
    """Convert float32 [-1, 1] audio to an int16 PCM array.

    The one float -> int16 conversion for WAV encoding and the speech SSE
    stream. Scale by 32768 so -1.0 -> -32768 and +1.0 -> +32768, then clip
    to [-32768, 32767] before casting; a 32767 multiplier would leave
    -32768 unreachable.
    """
    # Work in a private buffer. Backends can return shared or read-only
    # views, including transposed stereo samples.
    scaled = np.clip(audio, -1.0, 1.0, dtype=np.result_type(audio.dtype, np.float32))
    scaled *= 32768.0
    np.clip(scaled, -32768, 32767, out=scaled)
    return scaled.astype(np.int16, order="C")


def pcm16_wav_bytes(audio: np.ndarray, sample_rate: int, channels: int = 1) -> bytes:
    """A 16-bit PCM WAV of `audio` (C-contiguous frames, row-major)."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.setnframes(len(audio))
        for start in range(0, len(audio), _WAV_BLOCK_FRAMES):
            # wave accepts a contiguous buffer. Avoid a full-length PCM
            # array and a second byte string alongside the final WAV.
            w.writeframesraw(float_to_pcm16(audio[start:start + _WAV_BLOCK_FRAMES]))
    return buf.getvalue()


def wav_bytes_to_opus(wav_data: bytes) -> bytes:
    """Transcode WAV -> Opus (OGG) with an owned, time-bounded ffmpeg.

    Raises FfmpegUnavailableError when ffmpeg is missing and
    AudioFormatError when the conversion fails.
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise FfmpegUnavailableError("ffmpeg not found; cannot encode opus")
    with tempfile.TemporaryDirectory(prefix="muse-ffmpeg-") as raw_dir:
        work_dir = Path(raw_dir)
        input_path = work_dir / "input.wav"
        output_path = work_dir / "output.ogg"
        input_path.write_bytes(wav_data)
        try:
            proc = run_owned_command(
                [
                    ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "wav", "-i", str(input_path),
                    "-c:a", "libopus", "-b:a", "64k",
                    "-f", "ogg", str(output_path),
                ],
                capture_output=True,
                timeout=_FFMPEG_TIMEOUT_SECONDS,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise AudioFormatError(
                f"ffmpeg timed out after {_FFMPEG_TIMEOUT_SECONDS:g}s"
            ) from exc
        if proc.returncode != 0:
            detail = (proc.stderr or "")[:200]
            raise AudioFormatError(f"ffmpeg failed: {detail}")
        max_output = len(wav_data) + _OPUS_OUTPUT_SLACK_BYTES
        try:
            with output_path.open("rb") as handle:
                output = handle.read(max_output + 1)
        except OSError as exc:
            raise AudioFormatError("ffmpeg produced no readable Opus output") from exc
        if len(output) > max_output:
            raise AudioFormatError("ffmpeg Opus output exceeded its safety bound")
        if not output:
            raise AudioFormatError("ffmpeg produced empty Opus output")
        return output


def _try_import_soundfile() -> Any:
    try:
        import soundfile
        return soundfile
    except ImportError:
        return None


def _try_import_pydub() -> Any:
    try:
        import pydub
        return pydub
    except ImportError:
        return None


def encode_wav(
    audio: np.ndarray, sample_rate: int, channels: int = 1,
) -> bytes:
    """Encode float32 [-1, 1] audio to 16-bit PCM WAV bytes (stdlib ``wave``)."""
    return pcm16_wav_bytes(
        normalize_audio_shape(audio, channels), int(sample_rate), channels,
    )


def encode_flac(
    audio: np.ndarray, sample_rate: int, channels: int = 1,
) -> bytes:
    """Encode FLAC via ``soundfile``.

    Raises UnsupportedFormatError when ``soundfile`` is missing.
    """
    sf = _try_import_soundfile()
    if sf is None:
        raise UnsupportedFormatError(
            "flac format requires soundfile; "
            "install via `pip install soundfile` or use wav"
        )
    arr = normalize_audio_shape(audio, channels).astype(np.float32, copy=False)
    arr = np.clip(arr, -1.0, 1.0)
    buf = io.BytesIO()
    sf.write(buf, arr, int(sample_rate), format="FLAC")
    return buf.getvalue()


def encode_opus(
    audio: np.ndarray, sample_rate: int, channels: int = 1,
) -> bytes:
    """Encode Opus (OGG container) with the shared owned-ffmpeg encoder.

    Raises UnsupportedFormatError when ffmpeg is missing; any other
    encoding failure raises AudioFormatError.
    """
    wav = encode_wav(audio, sample_rate, channels)
    try:
        return wav_bytes_to_opus(wav)
    except FfmpegUnavailableError as exc:
        raise UnsupportedFormatError(
            "opus format requires ffmpeg on PATH; "
            "install ffmpeg or use wav/flac"
        ) from exc


def encode_mp3(
    audio: np.ndarray, sample_rate: int, channels: int = 1,
) -> bytes:
    """Encode MP3 by writing WAV in-memory then transcoding via pydub + ffmpeg.

    Raises UnsupportedFormatError when pydub or ffmpeg is missing.
    """
    pydub = _try_import_pydub()
    if pydub is None:
        raise UnsupportedFormatError(
            "mp3 format requires pydub; "
            "install via `pip install pydub` or use wav/flac"
        )
    if shutil.which("ffmpeg") is None:
        raise UnsupportedFormatError(
            "mp3 format requires ffmpeg on PATH; "
            "install ffmpeg or use wav/flac"
        )
    wav_bytes = encode_wav(audio, sample_rate, channels)
    seg = pydub.AudioSegment.from_wav(io.BytesIO(wav_bytes))
    out = io.BytesIO()
    seg.export(out, format="mp3", bitrate="128k")
    return out.getvalue()


@dataclass(frozen=True)
class AudioFormatSpec:
    """Content-Type and encoder entry in the shared audio encoder table."""

    content_type: str
    encode: Callable[[np.ndarray, int, int], bytes]


AUDIO_ENCODERS: dict[str, AudioFormatSpec] = {
    "wav": AudioFormatSpec("audio/wav", encode_wav),
    "flac": AudioFormatSpec("audio/flac", encode_flac),
    "opus": AudioFormatSpec("audio/ogg", encode_opus),
    "mp3": AudioFormatSpec("audio/mpeg", encode_mp3),
}


def encode_audio(
    audio: np.ndarray,
    sample_rate: int,
    channels: int,
    fmt: str,
    *,
    allowed: Collection[str] | None = None,
) -> bytes:
    """Encode audio via the shared ``AUDIO_ENCODERS`` table.

    Raises UnsupportedFormatError if ``fmt`` is unknown or excluded by
    ``allowed``.
    """
    if (allowed is not None and fmt not in allowed) or fmt not in AUDIO_ENCODERS:
        raise UnsupportedFormatError(f"unsupported audio format: {fmt!r}")
    return AUDIO_ENCODERS[fmt].encode(audio, sample_rate, channels)


def content_type_for(
    fmt: str, *, allowed: Collection[str] | None = None,
) -> str:
    """Return the HTTP Content-Type for ``fmt`` from ``AUDIO_ENCODERS``.

    Raises KeyError if ``fmt`` is unknown or excluded by ``allowed``.
    """
    if allowed is not None and fmt not in allowed:
        raise KeyError(fmt)
    return AUDIO_ENCODERS[fmt].content_type
