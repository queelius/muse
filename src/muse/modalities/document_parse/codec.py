"""Wire encoding, PDF validation, and synthetic probe PDF helper for document/parse."""
from __future__ import annotations

import os
import secrets
from typing import Any

from muse.modalities.document_parse.protocol import (
    DocumentParseResult,
    InvalidDocumentError,
)

DEFAULT_MAX_DOCUMENT_BYTES = 50 * 1024 * 1024  # 50 MiB
VALID_OUTPUT_FORMATS = frozenset({"markdown", "text", "json"})


def max_document_bytes() -> int:
    """Upper bound on uploaded document size (env ``MUSE_DOCUMENT_INPUT_MAX_BYTES``)."""
    raw = os.environ.get("MUSE_DOCUMENT_INPUT_MAX_BYTES")
    if raw:
        try:
            val = int(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return DEFAULT_MAX_DOCUMENT_BYTES


def validate_pdf_bytes(data: bytes) -> None:
    """Basic fast sanity checks on uploaded PDF bytes before offloading."""
    if not data or len(data) < 8:
        raise InvalidDocumentError("Uploaded file is empty or too small to be a valid PDF")
    if b"%PDF-" not in data[:1024]:
        raise InvalidDocumentError("Uploaded file does not have a valid PDF header (%PDF-)")


def encode_parse_result(
    result: DocumentParseResult,
    *,
    output_format: str = "markdown",
) -> dict[str, Any]:
    """Serialize a :class:`DocumentParseResult` into the HTTP JSON response body."""
    body: dict[str, Any] = {
        "id": f"docparse-{secrets.token_hex(12)}",
        "object": "document.parse",
        "model": result.model_id,
        "format": output_format,
        "markdown": result.markdown,
        "page_count": int(result.page_count),
        "elapsed_ms": int(result.elapsed_ms),
        "metadata": dict(result.metadata or {}),
    }
    if output_format == "text":
        body["text"] = result.text if result.text is not None else result.markdown
    return body


def minimal_probe_pdf(text: str = "Muse document parse probe.") -> bytes:
    """Build a tiny, spec-valid single-page PDF in pure Python (no external deps)."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET\n".encode("latin-1")
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n"
        ),
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        (
            f"5 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"endstream\nendobj\n"
        ),
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        (
            f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(out)
