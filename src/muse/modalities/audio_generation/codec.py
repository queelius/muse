"""Audio encoding for audio/generation responses.

Delegates to the shared encoder table in ``muse.modalities._common.audio_codec``
for WAV, FLAC, Opus, and MP3 encoding.
"""
from __future__ import annotations

import numpy as np

from muse.modalities._common.audio_codec import (
    UnsupportedFormatError,
    content_type_for as _shared_content_type_for,
    encode_audio as _shared_encode_audio,
    encode_flac,
    encode_mp3,
    encode_opus,
    encode_wav,
)

ALLOWED_OUTPUT_FORMATS = ("wav", "flac", "mp3", "opus")


def encode_audio(
    audio: np.ndarray,
    sample_rate: int,
    channels: int,
    response_format: str,
) -> bytes:
    """Dispatch audio encoding by ``response_format`` (wav | flac | mp3 | opus)."""
    return _shared_encode_audio(
        audio, sample_rate, channels, response_format, allowed=ALLOWED_OUTPUT_FORMATS,
    )


def content_type_for(response_format: str) -> str:
    """Map response_format -> Content-Type header value."""
    return _shared_content_type_for(response_format, allowed=ALLOWED_OUTPUT_FORMATS)


__all__ = [
    "ALLOWED_OUTPUT_FORMATS",
    "UnsupportedFormatError",
    "content_type_for",
    "encode_audio",
    "encode_flac",
    "encode_mp3",
    "encode_opus",
    "encode_wav",
]
