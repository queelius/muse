"""demucs-htdemucs: 4-stem Hybrid Transformer Demucs v4 audio source separation.

Serves ``POST /v1/audio/separate``. Splits audio into ``drums``, ``bass``,
``other``, and ``vocals`` (plus ``instrumental`` / ``no_<stem>`` convenience
mixes) using Meta's Hybrid Transformer Demucs v4 (MIT license). Demucs
downloads and caches its ~80 MB checkpoint automatically on first load/probe.

The Model class is ``DemucsSeparationModel``.
"""
from muse.modalities.audio_separation.runtimes.demucs import DemucsSeparationModel as Model


MANIFEST = {
    "model_id": "demucs-htdemucs",
    "modality": "audio/separation",
    "weights": "none",
    "description": (
        "Hybrid Transformer Demucs v4 (4-stem): separates audio into vocals, "
        "drums, bass, and other (plus instrumental mix). ~1.5 GB VRAM, MIT."
    ),
    "summary": "Separate songs or noisy recordings into clean vocals, drums, bass, other, and instrumental stems",
    "strengths": [
        "State-of-the-art 4-stem music and vocal isolation (Hybrid Transformer Demucs v4)",
        "Built-in 'instrumental' and 'no_<stem>' complement mixes for karaoke or ASR vocal cleanup",
        "Fast on GPU (~1.5 GB VRAM) with MIT license and zero torchaudio backend conflicts",
    ],
    "limits": [
        "First cold load downloads the ~80 MB htdemucs checkpoint into the local torch cache",
        "Always outputs at 44.1 kHz stereo (resampled automatically when input sample rate differs)",
    ],
    "quality_tier": "good",
    "license": "MIT",
    "pip_extras": (
        "torch>=2.1.0",
        "demucs>=4.0.0",
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "soundfile>=0.12.0",
    ),
    "system_packages": (),
    "capabilities": {
        "device": "auto",
        "memory_gb": 1.5,
        "demucs_model": "htdemucs",
        "stems": ["drums", "bass", "other", "vocals"],
        "sample_rate": 44100,
        "supports_instrumental": True,
    },
}
