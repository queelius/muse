"""wavlm-diarize: Ungated speaker diarization via Silero VAD + WavLM-SV.

Serves ``POST /v1/audio/diarize`` using Silero VAD (MIT) for speech activity
detection, ``microsoft/wavlm-base-plus-sv`` (MIT, VoxCeleb speaker x-vectors)
for voice embeddings, and agglomerative cosine clustering for automatic or
bounded speaker assignment. 100% ungated — no HuggingFace token required.

The Model class is ``WavlmDiarizationModel``.
"""
from muse.modalities.audio_diarization.runtimes.wavlm_vad import (
    WavlmDiarizationModel as Model,
)


MANIFEST = {
    "model_id": "wavlm-diarize",
    "modality": "audio/diarization",
    "hf_repo": "microsoft/wavlm-base-plus-sv",
    "revision": "feb593a6c23c1cc3d9510425c29b0a14d2b07b1e",
    "description": (
        "Silero VAD + WavLM-Base-Plus-SV speaker diarization (who spoke when): "
        "ungated MIT pipeline with automatic or bounded speaker clustering. ~1.2 GB VRAM."
    ),
    "summary": "Identify who spoke when in meetings, interviews, and podcasts (ungated MIT)",
    "strengths": [
        "100% ungated MIT pipeline (no HuggingFace token or gated pyannote agreement required)",
        "High-accuracy VoxCeleb WavLM x-vectors paired with Silero VAD and chronological speaker labeling",
        "Supports exact num_speakers or automatic estimation within [min_speakers, max_speakers]",
    ],
    "limits": [
        "Overlapping simultaneous crosstalk is assigned to the dominant speaker per window",
        "Very short utterances (<0.5s) are harder to distinguish reliably across similar voices",
    ],
    "quality_tier": "good",
    "license": "MIT",
    "pip_extras": (
        "torch>=2.1.0",
        "transformers>=4.40.0",
        "silero-vad>=5.1.0",
        "scikit-learn>=1.3.0",
        "scipy>=1.10.0",
        "numpy>=1.24.0",
        "soundfile>=0.12.0",
    ),
    "system_packages": (),
    "capabilities": {
        "device": "auto",
        "memory_gb": 1.2,
        "sample_rate": 16000,
        "supports_speaker_bounds": True,
        "supports_auto_speaker_count": True,
    },
}
