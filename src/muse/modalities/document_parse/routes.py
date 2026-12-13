"""FastAPI routes for ``POST /v1/documents/parse``."""
from __future__ import annotations

from fastapi import APIRouter, File, Form, UploadFile
from fastapi.responses import JSONResponse

from muse.core import config
from muse.core.errors import error_response
from muse.core.registry import ModalityRegistry
from muse.modalities._common.inference import offload_call
from muse.modalities._common.uploads import read_bounded
from muse.modalities.document_parse.codec import (
    VALID_OUTPUT_FORMATS,
    encode_parse_result,
    max_document_bytes,
    validate_pdf_bytes,
)
from muse.modalities.document_parse.protocol import InvalidDocumentError

MODALITY = "document/parse"



def build_router(registry: ModalityRegistry) -> APIRouter:
    router = APIRouter()

    @router.post("/v1/documents/parse")
    async def documents_parse(
        file: UploadFile = File(...),
        model: str | None = Form(None),
        output_format: str = Form("markdown"),
        ocr: bool | None = Form(None),
        formula_enrichment: bool | None = Form(None),
        max_pages: int | None = Form(None),
    ):
        fmt = str(output_format or "markdown").strip().lower()
        if fmt not in VALID_OUTPUT_FORMATS:
            return error_response(
                400,
                "invalid_parameter",
                f"output_format must be one of {sorted(VALID_OUTPUT_FORMATS)}; got {output_format!r}",
            )
        page_limit = config.get_positive("limits.document_max_pages")
        if max_pages is not None and not 1 <= max_pages <= page_limit:
            return error_response(
                400,
                "invalid_parameter",
                f"max_pages must be in [1, {page_limit}]; got {max_pages}",
            )

        backend = registry.get_or_404(MODALITY, model)

        limit = max_document_bytes()
        raw = await read_bounded(file, limit)
        if len(raw) > limit:
            return error_response(
                413, "payload_too_large", f"document exceeds maximum size of {limit} bytes",
            )

        try:
            validate_pdf_bytes(raw)
        except InvalidDocumentError as exc:
            return error_response(400, "invalid_document", str(exc))

        filename = (file.filename or "document.pdf").strip() or "document.pdf"
        kwargs: dict = {
            "filename": filename,
            "output_format": fmt,
            "max_pages": page_limit if max_pages is None else max_pages,
        }
        if ocr is not None:
            kwargs["ocr"] = ocr
        if formula_enrichment is not None:
            kwargs["formula_enrichment"] = formula_enrichment

        try:
            result = await offload_call(
                lambda: backend.parse(raw, **kwargs),
                lock=backend._inference_lock,
            )
        except InvalidDocumentError as exc:
            return error_response(400, "invalid_document", str(exc))

        body = encode_parse_result(result, output_format=fmt)
        body["model"] = backend.model_id
        return JSONResponse(content=body)

    return router
