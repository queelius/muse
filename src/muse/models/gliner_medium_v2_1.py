"""gliner-medium-v2.1: General-purpose zero-shot NER via GLiNER Medium v2.1.

Serves ``POST /v1/text/extract`` and ``POST /v1/text/redact`` using
``urchade/gliner_medium-v2.1`` (Apache-2.0, DeBERTa-v3-base backbone).
Fast general-purpose zero-shot entity extractor for arbitrary custom labels.

The Model class is ``GlinerExtractModel``.
"""
from muse.modalities.text_extract.runtimes.gliner import GlinerExtractModel as Model


MANIFEST = {
    "model_id": "gliner-medium-v2.1",
    "modality": "text/extract",
    "hf_repo": "urchade/gliner_medium-v2.1",
    "revision": "40ec419335d09393f298636f471328b722c6da9e",
    "description": (
        "GLiNER Medium v2.1: fast general-purpose English zero-shot entity "
        "extraction for arbitrary custom labels. ~1.2 GB VRAM, Apache-2.0."
    ),
    "summary": "Fast general-purpose English zero-shot entity extraction for custom labels",
    "strengths": [
        "Strong zero-shot accuracy across arbitrary domain-specific entity types",
        "Compact DeBERTa-v3-base backbone (~1.2 GB VRAM) with fast batch/window inference",
        "Apache-2.0 license with safetensors weights",
    ],
    "limits": [
        "English-focused (use gliner-multi-pii for multilingual text or PII-heavy scrubbing)",
        "First cold load fetches the DeBERTa-v3 backbone tokenizer into the local HF cache",
    ],
    "quality_tier": "good",
    "license": "Apache-2.0",
    "pip_extras": (
        "torch>=2.1.0",
        "gliner>=0.2.13",
        "sentencepiece>=0.2.0",
        "protobuf>=4.21.0",
    ),
    "system_packages": (),
    "capabilities": {
        "device": "auto",
        "memory_gb": 1.2,
        "allow_patterns": ["gliner_config.json", "model.safetensors", "README.md"],
        "supports_zero_shot": True,
        "supports_redaction": True,
        "languages": ["en"],
    },
}
