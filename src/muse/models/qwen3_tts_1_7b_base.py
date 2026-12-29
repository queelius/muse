"""Qwen3-TTS 1.7B Base: higher-fidelity speech in a saved (cloned) voice.

Each voice is a 1-30 s reference clip plus its transcript, saved with
``POST /v1/audio/speech/voices`` and removed with ``DELETE
/v1/audio/speech/voices/{name}``; ``voice`` picks one per request. The
bundled read-only ``narrator`` voice is the default. Saved voices live under
``<paths.home>/voices/qwen3-tts-1.7b-base/``.

The Model class is the generic ``Qwen3TTSRuntime`` in clone mode.
"""
from muse.modalities.audio_speech.runtimes.qwen3_tts import Qwen3TTSRuntime as Model


MANIFEST = {
    "model_id": "qwen3-tts-1.7b-base",
    "modality": "audio/speech",
    "hf_repo": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    "revision": "fd4b254389122332181a7c3db7f27e918eec64e3",
    "description": "Qwen3-TTS 1.7B Base: higher-fidelity TTS that clones saved reference voices, 24kHz",
    "summary": "Higher-fidelity speech in a saved voice cloned from a short clip, for expressive character voices",
    "strengths": [
        "1.7B parameter backbone: stronger speaker similarity and prosody than qwen3-tts-0.6b-base",
        "Clones a voice from a 1-30 s clip and its transcript; saved voices persist with bundled `narrator` default",
        "English and 9 other languages, detected automatically; Apache 2.0",
    ],
    "limits": [
        "Clone quality follows the reference: noisy or wrongly transcribed clips clone poorly",
        "No word timestamps, no speed control (`speed` is ignored); `stream: true` streams on CUDA only",
        "Uses ~4.5 GB VRAM (int8 weights on CUDA); heavier than qwen3-tts-0.6b-base and slow on CPU",
    ],
    "quality_tier": "best",
    "license": "Apache-2.0",
    "pip_extras": (
        "torch>=2.1.0",
        "numpy",
        "qwen-tts==0.1.1",
        # POST /v1/audio/speech/voices decodes the uploaded reference with
        # TorchCodec (muse.modalities._common.audio_decode) in this venv.
        "torchcodec>=0.12",
    ),
    # TorchCodec links ffmpeg's libav at import time.
    "system_packages": ("ffmpeg",),
    "capabilities": {
        # No speed control: a non-default `speed` is reported in X-Muse-Ignored.
        "supports_speed": False,
        "sample_rate": 24000,
        "device": "auto",
        # Same 1.7B talker + speech decoder footprint as qwen3-tts-1.7b-voicedesign.
        "memory_gb": 4.5,
        "int8_weights": True,
        "max_batch_size": 2,
        "warm_rows": 2,
        "stream_first_frames": 2,
        "stream_chunk_frames": 16,
        "mode": "clone",
        "supports_saved_voices": True,
        "voice_cloning": True,
    },
}
