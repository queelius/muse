"""document/parse modality.

Public surface:
  - MODALITY: "document/parse"
  - MODEL_OPTIONAL_PATHS: ("/v1/documents/parse",)
  - DISCOVERY: agent/MCP discovery metadata for POST /v1/documents/parse
  - PROBE_DEFAULTS: synthetic 1-page PDF probe
  - build_router(registry) -> APIRouter
  - DocumentParseModel, DocumentParseResult, InvalidDocumentError
  - DocumentParseClient

Bundled models:
  - docling-pdf: GPU-accelerated PDF layout, tables, and LaTeX formulas (Docling, MIT)
  - pymupdf-parse: fast weightless CPU PDF-to-Markdown baseline (PyMuPDF)
"""
from muse.modalities.document_parse.client import DocumentParseClient
from muse.modalities.document_parse.codec import minimal_probe_pdf
from muse.modalities.document_parse.protocol import (
    DocumentParseModel,
    DocumentParseResult,
    InvalidDocumentError,
)
from muse.modalities.document_parse.routes import build_router

MODALITY = "document/parse"

MODEL_OPTIONAL_PATHS = ("/v1/documents/parse",)

DISCOVERY = {
    "summary": (
        "Document parsing. Converts multi-page PDF documents into structured "
        "Markdown with headings, tables, LaTeX math, and document metadata."
    ),
    "use_for": [
        "converting academic papers, reports, or multi-page PDFs into clean Markdown/LaTeX",
        "extracting structured tables and headings from PDF documents for RAG pipelines",
    ],
    "not_for": [
        "reading a single cropped screenshot or photo (use image/ocr)",
        "summarizing text after extraction (use text/summarization or chat/completion)",
    ],
    "routes": [
        {
            "method": "POST",
            "path": "/v1/documents/parse",
            "request_content_type": "multipart/form-data",
            "response_content_type": "application/json",
            "compat": None,
            "mcp_tool": "muse_parse_document",
            "file_fields": ["file"],
            "media_fields": [],
            "example": {"model": "<model>", "output_format": "markdown"},
        },
    ],
}


def _probe_call(model):
    """Parse a minimal synthetic 1-page PDF during ``muse models probe``."""
    return model.parse(minimal_probe_pdf(), filename="probe.pdf")


PROBE_DEFAULTS = {
    "shape": "1-page synthetic PDF",
    "call": _probe_call,
}


__all__ = [
    "MODALITY",
    "MODEL_OPTIONAL_PATHS",
    "DISCOVERY",
    "PROBE_DEFAULTS",
    "build_router",
    "DocumentParseModel",
    "DocumentParseResult",
    "InvalidDocumentError",
    "DocumentParseClient",
]
