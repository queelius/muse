"""text/extract modality (zero-shot NER & PII redaction).

Public surface:
  - MODALITY: "text/extract"
  - MODEL_OPTIONAL_PATHS: ("/v1/text/extract", "/v1/text/redact")
  - DISCOVERY: agent/MCP discovery metadata for extract and redact routes
  - PROBE_DEFAULTS: short PII/NER probe sentence
  - build_router(registry) -> APIRouter
  - TextExtractModel, ExtractionResult, ExtractedEntity
  - TextExtractClient
"""
from muse.modalities.text_extract.client import TextExtractClient
from muse.modalities.text_extract.protocol import (
    DEFAULT_ENTITY_LABELS,
    DEFAULT_PII_LABELS,
    ExtractedEntity,
    ExtractionResult,
    TextExtractModel,
)
from muse.modalities.text_extract.routes import build_router

MODALITY = "text/extract"

MODEL_OPTIONAL_PATHS = ("/v1/text/extract", "/v1/text/redact")

DISCOVERY = {
    "summary": (
        "Zero-shot entity extraction and PII redaction. Extracts character-level "
        "spans for any user-supplied labels or redacts PII without LLM hallucination."
    ),
    "use_for": [
        "extracting named entities, fields, or custom spans with exact character offsets",
        "scrubbing PII (names, emails, phones, SSNs, addresses) from text or parsed PDFs",
    ],
    "not_for": [
        "document-level category classification or moderation (use text/classification)",
        "freeform rewriting or summarization (use text/summarization or chat/completion)",
    ],
    "routes": [
        {
            "method": "POST",
            "path": "/v1/text/extract",
            "request_content_type": "application/json",
            "response_content_type": "application/json",
            "compat": None,
            "mcp_tool": "muse_extract_text",
            "file_fields": [],
            "media_fields": [],
            "example": {
                "text": "Dr. Jane Smith emailed jane@example.com from Boston on May 4.",
                "labels": ["person", "email", "location", "date"],
            },
        },
        {
            "method": "POST",
            "path": "/v1/text/redact",
            "request_content_type": "application/json",
            "response_content_type": "application/json",
            "compat": None,
            "mcp_tool": "muse_redact_text",
            "file_fields": [],
            "media_fields": [],
            "example": {
                "text": "Contact Jane Smith at jane@example.com or 555-0199.",
                "replacement": "[{LABEL}]",
            },
        },
    ],
}

PROBE_DEFAULTS = {
    "shape": "1 short sentence, 3 labels",
    "call": lambda m: m.extract(
        "Alice emailed alice@example.com from Seattle.",
        ["person", "email", "location"],
    ),
}

__all__ = [
    "MODALITY",
    "MODEL_OPTIONAL_PATHS",
    "DISCOVERY",
    "PROBE_DEFAULTS",
    "DEFAULT_ENTITY_LABELS",
    "DEFAULT_PII_LABELS",
    "build_router",
    "TextExtractModel",
    "ExtractionResult",
    "ExtractedEntity",
    "TextExtractClient",
]
