"""Speaker diarization modality (``audio/diarization``): who spoke when.

Wire contract (multipart/form-data):
- ``POST /v1/audio/diarize``: ``file`` + optional speaker bounds -> JSON
  (``object: "audio.diarization"`` with ``speakers`` and timestamped ``segments``).

Bundled model:
- ``wavlm-diarize`` (Silero VAD + Microsoft WavLM-Base-Plus-SV x-vectors +
  agglomerative cosine clustering; MIT, 100% ungated).
"""
from muse.modalities.audio_diarization.client import AudioDiarizationClient
from muse.modalities.audio_diarization.protocol import (
    AudioDiarizationModel,
    DiarizationOptions,
    DiarizationResult,
    SpeakerSegment,
)
from muse.modalities.audio_diarization.routes import build_router

MODALITY = "audio/diarization"

# AST-read by discovery; keep as a literal tuple of paths.
MODEL_OPTIONAL_PATHS = ("/v1/audio/diarize",)

DISCOVERY = {
    "summary": (
        "Speaker diarization (who spoke when) using Silero VAD + WavLM-SV "
        "speaker x-vectors + agglomerative cosine clustering (MIT, ungated). "
        "Pairs cleanly with audio/transcription for speaker-attributed transcripts."
    ),
    "use_for": [
        "splitting meetings, interviews, or podcasts into timestamped speaker turns",
        "attributing speech segments to distinct speakers with automatic or bounded speaker counts",
    ],
    "not_for": [
        "converting speech to text (use audio/transcription)",
        "separating vocals from background music (use audio/separation)",
    ],
    "routes": [
        {
            "method": "POST",
            "path": "/v1/audio/diarize",
            "request_content_type": "multipart/form-data",
            "response_content_type": "application/json",
            "compat": None,
            "mcp_tool": "muse_diarize_audio",
            "file_fields": ["file"],
            "media_fields": [],
            "example": {
                "model": "<model>",
                "min_speakers": 1,
                "max_speakers": 4,
            },
        },
    ],
}


def _probe_call(model):
    """Diarize a synthetic 2.0s 16 kHz audio clip."""
    import numpy as np

    sr = 16000
    t = np.linspace(0.0, 2.0, 2 * sr, endpoint=False, dtype=np.float32)
    wav = 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
    result = model.diarize(wav, sr, DiarizationOptions(min_speakers=1, max_speakers=2))
    assert result.duration_seconds >= 1.9
    return {
        "duration_seconds": result.duration_seconds,
        "num_speakers": len(result.speakers),
        "segments": len(result.segments),
    }


PROBE_DEFAULTS = {
    "shape": "2.0s synthetic 16 kHz audio clip",
    "call": _probe_call,
}

__all__ = [
    "MODALITY",
    "MODEL_OPTIONAL_PATHS",
    "DISCOVERY",
    "PROBE_DEFAULTS",
    "build_router",
    "AudioDiarizationClient",
    "AudioDiarizationModel",
    "DiarizationOptions",
    "DiarizationResult",
    "SpeakerSegment",
]
