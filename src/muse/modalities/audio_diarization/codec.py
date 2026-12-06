"""Audio decoding and wire serialization helpers for ``audio/diarization``."""
from __future__ import annotations

import secrets
from typing import Any

from muse.modalities.audio_diarization.protocol import DiarizationResult
from muse.modalities.audio_process.codec import decode_audio_bytes


def encode_diarization_result(
    result: DiarizationResult,
    model_id: str | None = None,
) -> dict[str, Any]:
    segments = [
        {
            "speaker": seg.speaker,
            "start": round(float(seg.start), 3),
            "end": round(float(seg.end), 3),
            "duration": round(max(0.0, float(seg.end) - float(seg.start)), 3),
        }
        for seg in result.segments
    ]
    return {
        "id": f"diar-{secrets.token_hex(12)}",
        "object": "audio.diarization",
        "model": model_id or result.model_id,
        "duration_seconds": round(float(result.duration_seconds), 3),
        "num_speakers": len(result.speakers),
        "speakers": list(result.speakers),
        "segments": segments,
        "elapsed_ms": int(result.elapsed_ms),
        "metadata": dict(result.metadata or {}),
    }


__all__ = [
    "decode_audio_bytes",
    "encode_diarization_result",
]
