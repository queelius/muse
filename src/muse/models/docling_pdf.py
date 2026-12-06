"""docling-pdf: GPU-accelerated PDF-to-Markdown/LaTeX/tables parser via Docling.

Serves ``POST /v1/documents/parse``. Uses IBM Research's Docling pipeline
(MIT license) for layout analysis, table structure reconstruction, and LaTeX
formula enrichment. Docling downloads and caches its layout/table/formula
artifacts automatically on first load (and during ``muse pull``'s probe).

The Model class is ``DoclingParseModel``.
"""
from muse.modalities.document_parse.runtimes.docling import DoclingParseModel as Model


MANIFEST = {
    "model_id": "docling-pdf",
    "modality": "document/parse",
    "weights": "none",
    "description": (
        "Docling PDF parser: GPU-accelerated layout, table structure, and "
        "LaTeX formula enrichment to Markdown/JSON. ~1.5 GB VRAM, MIT."
    ),
    "summary": "Convert multi-page PDFs (papers, reports, tables, equations) into clean Markdown and LaTeX",
    "strengths": [
        "High-accuracy multi-column layout, gridded tables, and LaTeX math equations",
        "Fast once warm (~5+ pages/sec on a 12 GB RTX 3060 at ~1.5 GB VRAM)",
        "MIT license; commercial-friendly and supports optional per-request OCR toggle",
    ],
    "limits": [
        "First cold load downloads Docling layout/table/formula artifacts into the local HF cache",
        "Scanned image-only PDFs require passing ocr=true (slower than digital-text PDFs)",
        "Encrypted/password-protected PDFs are rejected",
    ],
    "quality_tier": "good",
    "license": "MIT",
    "pip_extras": (
        "torch>=2.1.0",
        "docling>=2.15.0",
        "pymupdf>=1.24.0",
    ),
    "system_packages": (),
    "capabilities": {
        "device": "auto",
        "memory_gb": 2.0,
        "supports_markdown": True,
        "supports_tables": True,
        "supports_math": True,
        "supports_ocr": True,
        "supports_json": True,
        "default_formula_enrichment": True,
        "default_ocr": False,
    },
}
