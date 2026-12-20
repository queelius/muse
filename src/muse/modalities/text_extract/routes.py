"""FastAPI routes for ``POST /v1/text/extract`` and ``POST /v1/text/redact``."""
from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from muse.core.errors import error_response
from muse.core.registry import ModalityRegistry
from muse.modalities._common.inference import offload_call
from muse.modalities.text_extract.codec import (
    apply_redactions,
    encode_extract_result,
    encode_redact_result,
)
from muse.modalities.text_extract.protocol import (
    DEFAULT_ENTITY_LABELS,
    DEFAULT_PII_LABELS,
)

MODALITY = "text/extract"

_MAX_TEXT_CHARS = 500_000
_MAX_LABELS = 64


class ExtractRequest(BaseModel):
    text: str = Field(..., description="Input text to extract entities from.")
    labels: list[str] | None = Field(
        None,
        description="Entity labels to extract (defaults to standard entity types).",
    )
    model: str | None = Field(None, description="Model ID (optional; defaults to first enabled).")
    threshold: float = Field(0.5, ge=0.0, le=1.0, description="Minimum confidence score in [0, 1].")
    flat_ner: bool = Field(True, description="Disallow nested overlapping entity spans.")


class RedactRequest(BaseModel):
    text: str = Field(..., description="Input text to redact PII/entities from.")
    labels: list[str] | None = Field(
        None,
        description="Entity labels to redact (defaults to standard PII categories).",
    )
    replacement: str = Field(
        "[{LABEL}]",
        # One copy is written per redacted entity, so the template stays short.
        max_length=256,
        description="Replacement template ('[{LABEL}]', '[REDACTED]', or 'mask'; at most 256 characters).",
    )
    model: str | None = Field(None, description="Model ID (optional; defaults to first enabled).")
    threshold: float = Field(0.5, ge=0.0, le=1.0, description="Minimum confidence score in [0, 1].")


def _clean_labels(raw: list[str] | None, default: tuple[str, ...]) -> tuple[list[str] | None, JSONResponse | None]:
    items = list(default) if raw is None else [str(x).strip() for x in raw if str(x).strip()]
    if not items:
        return None, error_response(400, "invalid_parameter", "labels must contain at least one non-empty label")
    if len(items) > _MAX_LABELS:
        return None, error_response(
            400, "invalid_parameter", f"labels may contain at most {_MAX_LABELS} items; got {len(items)}",
        )
    # Preserve order while deduplicating.
    deduped = list(dict.fromkeys(items))
    return deduped, None


def build_router(registry: ModalityRegistry) -> APIRouter:
    router = APIRouter()

    @router.post("/v1/text/extract")
    async def text_extract(req: ExtractRequest):
        if len(req.text) > _MAX_TEXT_CHARS:
            return error_response(
                400, "invalid_parameter",
                f"text exceeds maximum length of {_MAX_TEXT_CHARS} characters",
            )
        labels, err = _clean_labels(req.labels, DEFAULT_ENTITY_LABELS)
        if err is not None:
            return err
        assert labels is not None

        backend = registry.get_or_404(MODALITY, req.model)
        result = await offload_call(
            lambda: backend.extract(
                req.text,
                labels,
                threshold=float(req.threshold),
                flat_ner=bool(req.flat_ner),
            ),
            lock=backend._inference_lock,
        )
        body = encode_extract_result(result)
        body["model"] = backend.model_id
        return JSONResponse(content=body)

    @router.post("/v1/text/redact")
    async def text_redact(req: RedactRequest):
        if len(req.text) > _MAX_TEXT_CHARS:
            return error_response(
                400, "invalid_parameter",
                f"text exceeds maximum length of {_MAX_TEXT_CHARS} characters",
            )
        labels, err = _clean_labels(req.labels, DEFAULT_PII_LABELS)
        if err is not None:
            return err
        assert labels is not None

        backend = registry.get_or_404(MODALITY, req.model)
        result = await offload_call(
            lambda: backend.extract(
                req.text,
                labels,
                threshold=float(req.threshold),
                flat_ner=True,
            ),
            lock=backend._inference_lock,
        )
        redacted_text, applied = apply_redactions(
            req.text, result.entities, replacement=req.replacement,
        )
        body = encode_redact_result(
            redacted_text=redacted_text,
            redacted_entities=applied,
            result=result,
        )
        body["model"] = backend.model_id
        return JSONResponse(content=body)

    return router
