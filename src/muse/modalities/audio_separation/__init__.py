"""Audio source separation modality (``audio/separation``): stem isolation via Demucs v4.

Wire contract (multipart/form-data):
- ``POST /v1/audio/separate``: ``file`` + optional ``stems`` (e.g. ``vocals``,
  ``drums``, ``bass``, ``other``, ``instrumental``, ``no_vocals``) -> JSON
  (``object: "audio.separation"`` with base64 stems) or raw audio for a single stem.

Bundled models:
- ``demucs-htdemucs`` (4-stem Hybrid Transformer Demucs, MIT)
- ``demucs-htdemucs-6s`` (6-stem + guitar/piano Hybrid Transformer Demucs, MIT)
"""
from muse.modalities.audio_separation.client import AudioSeparationClient
from muse.modalities.audio_separation.protocol import (
    AudioSeparationModel,
    SeparationOptions,
    SeparationResult,
)
from muse.modalities.audio_separation.routes import build_router

MODALITY = "audio/separation"

# AST-read by discovery; keep as a literal tuple of paths.
MODEL_OPTIONAL_PATHS = ("/v1/audio/separate",)

DISCOVERY = {
    "summary": (
        "Music and speech stem separation powered by Hybrid Transformer Demucs v4 "
        "(MIT). Splits audio into vocals, drums, bass, other (or 6 stems with "
        "guitar & piano), plus an 'instrumental' / 'no_<stem>' convenience mix."
    ),
    "use_for": [
        "isolating clean vocals from music or noisy recordings before transcription",
        "extracting instrumental/karaoke backing tracks or individual music stems",
    ],
    "not_for": [
        "trimming silence, loudness mastering, or seamless looping (use audio/process)",
        "generating new music or SFX from text prompts (use audio/generation)",
    ],
    "routes": [
        {
            "method": "POST",
            "path": "/v1/audio/separate",
            "request_content_type": "multipart/form-data",
            "response_content_type": "application/json",
            "compat": None,
            "mcp_tool": "muse_separate_audio",
            "file_fields": ["file"],
            "media_fields": ["stems[].b64_audio"],
            "example": {
                "model": "<model>",
                "stems": "vocals,instrumental",
            },
        },
    ],
}


def _probe_call(model):
    """Separate a 1.0s synthetic stereo 44.1 kHz tone."""
    import numpy as np

    sr = 44100
    t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
    tone = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    stereo = np.stack([tone, tone], axis=-1)
    result = model.separate(stereo, sr, SeparationOptions(stems=("vocals",), shifts=0))
    assert "vocals" in result.stems
    assert result.sample_rate > 0
    return {
        "sample_rate": result.sample_rate,
        "available_stems": result.available_stems,
        "returned_stems": list(result.stems.keys()),
    }


PROBE_DEFAULTS = {
    "shape": "1.0s synthetic stereo 44.1 kHz sine tone",
    "call": _probe_call,
}

__all__ = [
    "MODALITY",
    "MODEL_OPTIONAL_PATHS",
    "DISCOVERY",
    "PROBE_DEFAULTS",
    "build_router",
    "AudioSeparationClient",
    "AudioSeparationModel",
    "SeparationOptions",
    "SeparationResult",
]
