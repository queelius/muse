"""Audio decoding and multi-stem wire encoding for ``audio/separation``."""
from __future__ import annotations

import base64
import io
import secrets
from typing import Any

import numpy as np

from muse.modalities._common.audio_codec import pcm16_wav_bytes
from muse.modalities.audio_process.codec import decode_audio_bytes
from muse.modalities.audio_separation.protocol import SeparationResult

ALLOWED_OUTPUT_FORMATS = ("wav", "flac")
ALLOWED_RESPONSE_FORMATS = ("json", "audio")


def encode_stem_bytes(audio: np.ndarray, sample_rate: int, fmt: str = "wav") -> tuple[bytes, str]:
    """Encode a float32 ``[-1, 1]`` waveform into WAV or FLAC bytes + MIME type."""
    arr = np.asarray(audio, dtype=np.float32)
    arr = np.clip(arr, -1.0, 1.0)
    if fmt == "wav":
        return pcm16_wav_bytes(arr, sample_rate), "audio/wav"
    if fmt == "flac":
        try:
            import soundfile as sf  # noqa: PLC0415
        except ImportError as exc:
            raise ValueError("FLAC encoding requires soundfile") from exc
        buf = io.BytesIO()
        sf.write(buf, arr, int(sample_rate), format="FLAC", subtype="PCM_16")
        return buf.getvalue(), "audio/flac"
    raise ValueError(f"unsupported output_format: {fmt!r}")


def encode_separation_result(
    result: SeparationResult,
    *,
    output_format: str = "wav",
    model_id: str | None = None,
) -> dict[str, Any]:
    encoded_stems: list[dict[str, Any]] = []
    for name, wav in result.stems.items():
        raw, mime = encode_stem_bytes(wav, result.sample_rate, fmt=output_format)
        encoded_stems.append(
            {
                "name": name,
                "format": output_format,
                "content_type": mime,
                "b64_audio": base64.b64encode(raw).decode("ascii"),
            }
        )
    return {
        "id": f"sep-{secrets.token_hex(12)}",
        "object": "audio.separation",
        "model": model_id or result.model_id,
        "sample_rate": int(result.sample_rate),
        "duration_seconds": round(float(result.duration_seconds), 4),
        "available_stems": list(result.available_stems),
        "stems": encoded_stems,
        "elapsed_ms": int(result.elapsed_ms),
        "metadata": dict(result.metadata or {}),
    }


__all__ = [
    "ALLOWED_OUTPUT_FORMATS",
    "ALLOWED_RESPONSE_FORMATS",
    "decode_audio_bytes",
    "encode_stem_bytes",
    "encode_separation_result",
]
