"""gliner-multi-pii: Multilingual zero-shot NER and PII redaction via GLiNER.

Serves ``POST /v1/text/extract`` and ``POST /v1/text/redact`` using
``urchade/gliner_multi_pii-v1`` (Apache-2.0, mDeBERTa-v3 backbone). Extracts
arbitrary user-supplied entity labels with exact character offsets and powers
hallucination-free PII redaction across long documents via overlapping window
chunking.

The Model class is ``GlinerExtractModel``.
"""
from muse.modalities.text_extract.runtimes.gliner import GlinerExtractModel as Model


MANIFEST = {
    "model_id": "gliner-multi-pii",
    "modality": "text/extract",
    "hf_repo": "urchade/gliner_multi_pii-v1",
    "revision": "1fcf13e85f4eef5394e1fcd406cf2ca9ea82351d",
    "description": (
        "GLiNER Multi-PII v1: multilingual zero-shot named entity extraction "
        "and PII redaction with exact character spans. ~1.5 GB VRAM, Apache-2.0."
    ),
    "summary": "Zero-shot multilingual entity extraction and PII redaction with exact character offsets",
    "strengths": [
        "Extracts any custom user-supplied entity labels without fine-tuning",
        "Purpose-tuned for PII categories (names, emails, phones, SSNs, addresses, IDs) across languages",
        "Exact character-span extraction and non-overlapping redaction without LLM hallucination",
    ],
    "limits": [
        "First cold load fetches the mDeBERTa-v3 backbone tokenizer into the local HF cache",
        "Very long documents (>1200 chars) are processed via overlapping windows",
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
        "memory_gb": 1.5,
        "supports_pii": True,
        "supports_zero_shot": True,
        "supports_redaction": True,
        "languages": ["multilingual"],
    },
}
