"""GPU-accelerated PDF-to-Markdown/LaTeX runtime backed by Docling.

Keeps Docling's ``DocumentConverter`` warm in VRAM (layout analysis, table
structure, and LaTeX formula enrichment) for ~5+ pages/sec throughput on a
12 GB GPU. Heavy deps (torch, docling, pymupdf) are deferred inside
``_ensure_deps()``.
"""
from __future__ import annotations

import logging
import os
import tempfile
import time
from typing import Any

from muse.core.runtime_helpers import LoadTimer, select_device
from muse.modalities.document_parse.codec import validate_pdf_bytes
from muse.modalities.document_parse.protocol import (
    DocumentParseResult,
    InvalidDocumentError,
)

logger = logging.getLogger(__name__)

# Deferred-import sentinels (patched by unit tests).
torch: Any = None
docling_converter_cls: Any = None
docling_input_format: Any = None
docling_pdf_options_cls: Any = None
docling_pdf_format_option_cls: Any = None
docling_accel_device: Any = None
docling_accel_options_cls: Any = None
pymupdf: Any = None


def _ensure_deps() -> None:
    global torch, docling_converter_cls, docling_input_format
    global docling_pdf_options_cls, docling_pdf_format_option_cls
    global docling_accel_device, docling_accel_options_cls, pymupdf
    if torch is None:
        try:
            import torch as _torch  # noqa: PLC0415
            torch = _torch
        except Exception as exc:  # noqa: BLE001
            logger.debug("docling runtime: torch import unavailable: %s", exc)
    if pymupdf is None:
        try:
            import pymupdf as _pymupdf  # noqa: PLC0415
            pymupdf = _pymupdf
        except Exception as exc:  # noqa: BLE001
            logger.debug("docling runtime: pymupdf unavailable for pre-validation: %s", exc)
    if docling_converter_cls is None:
        try:
            from docling.datamodel.base_models import InputFormat  # noqa: PLC0415
            from docling.datamodel.pipeline_options import PdfPipelineOptions  # noqa: PLC0415
            from docling.document_converter import (  # noqa: PLC0415
                DocumentConverter,
                PdfFormatOption,
            )
            docling_converter_cls = DocumentConverter
            docling_input_format = InputFormat
            docling_pdf_options_cls = PdfPipelineOptions
            docling_pdf_format_option_cls = PdfFormatOption
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "DoclingParseModel requires docling; run `muse pull docling-pdf`"
            ) from exc
    if docling_accel_options_cls is None:
        try:
            from docling.datamodel.accelerator_options import (  # noqa: PLC0415
                AcceleratorDevice,
                AcceleratorOptions,
            )
            docling_accel_device = AcceleratorDevice
            docling_accel_options_cls = AcceleratorOptions
        except Exception:  # noqa: BLE001
            pass


def _inspect_pdf_metadata(document: bytes) -> tuple[int | None, dict[str, Any]]:
    """Use PyMuPDF (when available) to validate encryption/page count upfront."""
    if pymupdf is None:
        return None, {}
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
        meta = doc.metadata or {}
        return page_count, {
            "title": (meta.get("title") or "").strip() or None,
            "author": (meta.get("author") or "").strip() or None,
            "creator": (meta.get("creator") or "").strip() or None,
        }
    finally:
        doc.close()


class DoclingParseModel:
    """GPU-accelerated layout, table, and LaTeX formula PDF parser via Docling."""

    def __init__(
        self,
        *,
        model_id: str = "docling-pdf",
        device: str = "auto",
        default_formula_enrichment: bool = True,
        default_ocr: bool = False,
        **_: Any,
    ) -> None:
        _ensure_deps()
        self.model_id = model_id
        self._device = select_device(device, torch_module=torch)
        self._default_formula_enrichment = bool(default_formula_enrichment)
        self._default_ocr = bool(default_ocr)
        self._converters: dict[tuple[bool, bool], Any] = {}
        with LoadTimer(model_id, logger):
            # Eagerly initialize the default converter so layout/table/formula
            # weights load into VRAM during worker startup rather than on the
            # first HTTP request.
            converter = self._build_converter(
                do_formula_enrichment=self._default_formula_enrichment,
                do_ocr=self._default_ocr,
            )
            init_fn = getattr(converter, "initialize_pipeline", None)
            if callable(init_fn) and docling_input_format is not None:
                try:
                    init_fn(docling_input_format.PDF)
                except Exception:  # noqa: BLE001
                    logger.debug("docling initialize_pipeline skipped", exc_info=True)
            self._converters[(self._default_formula_enrichment, self._default_ocr)] = converter

    def _build_converter(self, *, do_formula_enrichment: bool, do_ocr: bool) -> Any:
        opts = docling_pdf_options_cls()
        if hasattr(opts, "do_table_structure"):
            opts.do_table_structure = True
        if hasattr(opts, "do_ocr"):
            opts.do_ocr = do_ocr
        if hasattr(opts, "do_formula_enrichment"):
            opts.do_formula_enrichment = do_formula_enrichment
        if docling_accel_options_cls is not None and docling_accel_device is not None:
            dev_map = {
                "cuda": getattr(docling_accel_device, "CUDA", None),
                "mps": getattr(docling_accel_device, "MPS", None),
                "cpu": getattr(docling_accel_device, "CPU", None),
            }
            accel_dev = dev_map.get(
                "cuda" if self._device.startswith("cuda") else self._device,
                getattr(docling_accel_device, "AUTO", None),
            )
            if accel_dev is not None:
                try:
                    opts.accelerator_options = docling_accel_options_cls(device=accel_dev)
                except Exception:  # noqa: BLE001
                    pass
        return docling_converter_cls(
            format_options={
                docling_input_format.PDF: docling_pdf_format_option_cls(pipeline_options=opts),
            }
        )

    def _get_converter(self, *, do_formula_enrichment: bool, do_ocr: bool) -> Any:
        key = (bool(do_formula_enrichment), bool(do_ocr))
        conv = self._converters.get(key)
        if conv is None:
            conv = self._build_converter(
                do_formula_enrichment=key[0], do_ocr=key[1],
            )
            self._converters[key] = conv
        return conv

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
        page_count, pdf_meta = _inspect_pdf_metadata(document)
        if max_pages is not None and page_count is not None and page_count > max_pages:
            raise InvalidDocumentError(
                f"PDF has {page_count} pages, exceeding max_pages={max_pages}"
            )

        use_formula = (
            self._default_formula_enrichment
            if formula_enrichment is None else bool(formula_enrichment)
        )
        use_ocr = self._default_ocr if ocr is None else bool(ocr)
        converter = self._get_converter(
            do_formula_enrichment=use_formula, do_ocr=use_ocr,
        )

        # Write to a private temp file (Docling accepts a filesystem path).
        fd, tmp_path = tempfile.mkstemp(prefix="muse-docling-", suffix=".pdf")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(document)
            # Docling enforces this even when PyMuPDF metadata is unavailable.
            options = {"max_num_pages": max_pages} if max_pages is not None else {}
            doc_result = converter.convert(tmp_path, **options)
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

        doc_obj = doc_result.document
        markdown = doc_obj.export_to_markdown()
        if not markdown.endswith("\n"):
            markdown += "\n"
        plain_text = None
        if output_format == "text":
            export_txt = getattr(doc_obj, "export_to_text", None)
            plain_text = export_txt() if callable(export_txt) else markdown

        if page_count is None:
            pages = getattr(doc_obj, "pages", None)
            page_count = len(pages) if pages is not None else 1

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        metadata: dict[str, Any] = {
            "filename": filename,
            **pdf_meta,
            "formula_enrichment": use_formula,
            "ocr": use_ocr,
            "device": self._device,
        }
        if output_format == "json":
            export_dict = getattr(doc_obj, "export_to_dict", None)
            if callable(export_dict):
                metadata["document"] = export_dict()

        return DocumentParseResult(
            markdown=markdown,
            text=plain_text,
            page_count=page_count,
            model_id=self.model_id,
            elapsed_ms=elapsed_ms,
            metadata=metadata,
        )
