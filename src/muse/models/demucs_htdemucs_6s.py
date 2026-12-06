"""demucs-htdemucs-6s: 6-stem Hybrid Transformer Demucs v4 (+ guitar & piano).

Serves ``POST /v1/audio/separate``. Splits audio into ``drums``, ``bass``,
``other``, ``vocals``, ``guitar``, and ``piano`` (plus ``instrumental`` /
``no_<stem>`` mixes) using Meta's Hybrid Transformer Demucs v4 (MIT license).

The Model class is ``DemucsSeparationModel``.
"""
from muse.modalities.audio_separation.runtimes.demucs import DemucsSeparationModel as Model


MANIFEST = {
    "model_id": "demucs-htdemucs-6s",
    "modality": "audio/separation",
    "weights": "none",
    "description": (
        "Hybrid Transformer Demucs v4 (6-stem): separates audio into vocals, "
        "drums, bass, guitar, piano, and other. ~1.6 GB VRAM, MIT."
    ),
    "summary": "6-stem music separation into vocals, drums, bass, guitar, piano, and other",
    "strengths": [
        "Adds dedicated guitar and piano stems on top of drums, bass, vocals, and other",
        "MIT license, ~1.6 GB VRAM, supports 'instrumental' and 'no_<stem>' mixes",
    ],
    "limits": [
        "Piano stem quality can bleed slightly more than 4-stem htdemucs on dense mixes",
        "First cold load downloads the ~80 MB htdemucs_6s checkpoint into the local torch cache",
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
        "memory_gb": 1.6,
        "demucs_model": "htdemucs_6s",
        "stems": ["drums", "bass", "other", "vocals", "guitar", "piano"],
        "sample_rate": 44100,
        "supports_instrumental": True,
    },
}
