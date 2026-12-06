"""Fast CPU PDF-to-Markdown runtime backed by PyMuPDF.

Extracts headings (via median body-font-size heuristics), body paragraphs,
Markdown tables (via ``page.find_tables()``), page boundaries, and PDF metadata
with zero neural weights.
"""
from __future__ import annotations

import logging
import statistics
import time
from typing import Any

from muse.core.runtime_helpers import LoadTimer
from muse.modalities.document_parse.codec import validate_pdf_bytes
from muse.modalities.document_parse.protocol import (
    DocumentParseResult,
    InvalidDocumentError,
)

logger = logging.getLogger(__name__)

# Deferred-import sentinel (patched by unit tests).
pymupdf: Any = None


def _ensure_deps() -> None:
    global pymupdf
    if pymupdf is None:
        try:
            import pymupdf as _pymupdf  # noqa: PLC0415
            pymupdf = _pymupdf
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "PyMuPDFParseModel requires pymupdf; run `muse pull pymupdf-parse`"
            ) from exc


def _escape_md_cell(value: Any) -> str:
    if value is None:
        return ""
    text = " ".join(str(value).splitlines()).strip()
    return text.replace("|", "\\|")


def _format_markdown_table(rows: list[list[Any]]) -> str:
    cleaned = [
        [_escape_md_cell(c) for c in row]
        for row in rows
        if any((str(c) if c is not None else "").strip() for c in row)
    ]
    if not cleaned:
        return ""
    width = max(len(r) for r in cleaned)
    normalized = [r + [""] * (width - len(r)) for r in cleaned]
    header = normalized[0]
    body = normalized[1:]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for row in body:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _rect_overlaps_any(
    rect: tuple[float, float, float, float],
    boxes: list[tuple[float, float, float, float]],
) -> bool:
    x0, y0, x1, y1 = rect
    area = max(0.0, (x1 - x0) * (y1 - y0))
    if area <= 0:
        return False
    for bx0, by0, bx1, by1 in boxes:
        ix0 = max(x0, bx0)
        iy0 = max(y0, by0)
        ix1 = min(x1, bx1)
        iy1 = min(y1, by1)
        if ix1 > ix0 and iy1 > iy0:
            if ((ix1 - ix0) * (iy1 - iy0)) / area >= 0.4:
                return True
    return False


class PyMuPDFParseModel:
    """Fast CPU PDF parser using PyMuPDF layout + table extraction."""

    def __init__(
        self,
        *,
        model_id: str = "pymupdf-parse",
        device: str = "cpu",
        **_: Any,
    ) -> None:
        with LoadTimer(model_id, logger):
            _ensure_deps()
        self.model_id = model_id
        self._device = device

    def parse(
        self,
        document: bytes,
        *,
        filename: str = "document.pdf",
        output_format: str = "markdown",
        ocr: bool | None = None,
        formula_enrichment: bool | None = None,
        max_pages: int | None = None,
    ) -> DocumentParseResult:
        _ensure_deps()
        t0 = time.perf_counter()
        validate_pdf_bytes(document)

        try:
            doc = pymupdf.open(stream=document, filetype="pdf")
        except Exception as exc:  # noqa: BLE001
            raise InvalidDocumentError(f"Could not open PDF: {exc}") from exc

        try:
            if not getattr(doc, "is_pdf", True):
                raise InvalidDocumentError("File is not a PDF document")
            if getattr(doc, "needs_pass", False):
                raise InvalidDocumentError("Encrypted/password-protected PDFs are not supported")
            page_count = int(doc.page_count)
            if page_count <= 0:
                raise InvalidDocumentError("PDF contains zero pages")
            if max_pages is not None and page_count > max_pages:
                raise InvalidDocumentError(
                    f"PDF has {page_count} pages, exceeding max_pages={max_pages}"
                )

            meta = doc.metadata or {}
            font_sizes: list[float] = []
            for page in doc:
                data = page.get_text("dict")
                for block in data.get("blocks", []):
                    if block.get("type") != 0:
                        continue
                    for line in block.get("lines", []):
                        for span in line.get("spans", []):
                            text = (span.get("text") or "").strip()
                            if text:
                                font_sizes.append(round(float(span.get("size", 10.0)), 1))

            body_size = statistics.median(font_sizes) if font_sizes else 10.0
            page_sections: list[str] = []
            plain_sections: list[str] = []
            total_tables = 0
            page_summaries: list[dict[str, Any]] = []

            for page_index, page in enumerate(doc, start=1):
                table_items: list[tuple[float, str]] = []
                table_boxes: list[tuple[float, float, float, float]] = []
                try:
                    finder = page.find_tables()
                    for table in getattr(finder, "tables", []):
                        rows = table.extract()
                        md_table = _format_markdown_table(rows)
                        if md_table:
                            bbox = tuple(float(v) for v in table.bbox)
                            table_boxes.append(bbox)
                            table_items.append((bbox[1], md_table))
                            total_tables += 1
                except Exception:  # noqa: BLE001
                    pass

                text_items: list[tuple[float, str]] = []
                plain_items: list[tuple[float, str]] = []
                page_dict = page.get_text("dict")
                for block in page_dict.get("blocks", []):
                    if block.get("type") != 0:
                        continue
                    bbox = tuple(float(v) for v in block.get("bbox", (0, 0, 0, 0)))
                    if table_boxes and _rect_overlaps_any(bbox, table_boxes):
                        continue

                    block_lines: list[str] = []
                    block_max_size = 0.0
                    is_bold_block = True
                    for line in block.get("lines", []):
                        parts: list[str] = []
                        for span in line.get("spans", []):
                            txt = span.get("text") or ""
                            if not txt.strip():
                                if txt:
                                    parts.append(" ")
                                continue
                            sz = float(span.get("size", body_size))
                            if sz > block_max_size:
                                block_max_size = sz
                            flags = int(span.get("flags", 0))
                            if not (flags & 16):
                                is_bold_block = False
                            parts.append(txt)
                        joined = "".join(parts).strip()
                        if joined:
                            block_lines.append(joined)

                    if not block_lines:
                        continue
                    paragraph = " ".join(block_lines)
                    plain_items.append((bbox[1], paragraph))
                    if block_max_size >= body_size * 1.45 and len(paragraph) <= 180:
                        formatted = f"# {paragraph}"
                    elif block_max_size >= body_size * 1.2 and len(paragraph) <= 180:
                        formatted = f"## {paragraph}"
                    elif is_bold_block and block_max_size >= body_size * 1.05 and len(paragraph) <= 120:
                        formatted = f"### {paragraph}"
                    else:
                        formatted = paragraph
                    text_items.append((bbox[1], formatted))

                combined = sorted(text_items + table_items, key=lambda item: item[0])
                body = "\n\n".join(content for _, content in combined).strip()
                page_sections.append(
                    f"<!-- page {page_index} -->\n\n{body}" if body else f"<!-- page {page_index} -->"
                )
                plain_body = "\n\n".join(
                    content for _, content in sorted(plain_items, key=lambda item: item[0])
                ).strip()
                if plain_body:
                    plain_sections.append(plain_body)
                page_summaries.append(
                    {
                        "page": page_index,
                        "width": round(float(page.rect.width), 2),
                        "height": round(float(page.rect.height), 2),
                        "tables": len(table_items),
                        "chars": len(body),
                    }
                )

            markdown = "\n\n---\n\n".join(page_sections).strip() + "\n"
            plain_text = "\n\n".join(plain_sections).strip() + ("\n" if plain_sections else "")
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            return DocumentParseResult(
                markdown=markdown,
                text=plain_text,
                page_count=page_count,
                model_id=self.model_id,
                elapsed_ms=elapsed_ms,
                metadata={
                    "filename": filename,
                    "title": (meta.get("title") or "").strip() or None,
                    "author": (meta.get("author") or "").strip() or None,
                    "creator": (meta.get("creator") or "").strip() or None,
                    "body_font_size": body_size,
                    "tables_detected": total_tables,
                    "pages": page_summaries,
                },
            )
        finally:
            doc.close()
