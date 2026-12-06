"""pymupdf-parse: fast CPU PDF-to-Markdown baseline (no neural weights).

Serves ``POST /v1/documents/parse``. Uses PyMuPDF for instant heading
heuristics, body paragraphs, Markdown table extraction, and document metadata
on CPU with zero GPU VRAM.

The Model class is ``PyMuPDFParseModel``.
"""
from muse.modalities.document_parse.runtimes.pymupdf import PyMuPDFParseModel as Model


MANIFEST = {
    "model_id": "pymupdf-parse",
    "modality": "document/parse",
    "weights": "none",
    "description": (
        "PyMuPDF fast CPU PDF parser: headings, body text, Markdown tables, "
        "and document metadata with zero neural weights or GPU usage."
    ),
    "summary": "Ultra-fast CPU PDF-to-Markdown extraction for digital-text PDFs with zero VRAM",
    "strengths": [
        "Zero GPU VRAM and sub-second startup; runs purely on CPU",
        "Extracts headings, paragraphs, Markdown tables, and PDF metadata",
        "Great lightweight baseline or fallback when LaTeX math/OCR is not needed",
    ],
    "limits": [
        "Digital-text PDFs only (no OCR for scanned image pages)",
        "Does not reconstruct LaTeX math equations or complex multi-column layouts (use docling-pdf)",
        "PyMuPDF is AGPL-3.0 (commercial license required for closed-source distribution)",
    ],
    "quality_tier": "draft",
    "license": "AGPL-3.0",
    "pip_extras": (
        "pymupdf>=1.24.0",
    ),
    "system_packages": (),
    "capabilities": {
        "device": "cpu",
        "memory_gb": 0.3,
        "supports_markdown": True,
        "supports_tables": True,
        "supports_math": False,
        "supports_ocr": False,
        "supports_json": False,
    },
}
