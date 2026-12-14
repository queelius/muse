"""FastAPI router for /v1/embeddings.

Follows OpenAI's /v1/embeddings contract:
  - `input`: str | list[str] (required, at least one non-empty)
  - `model`: str (optional; uses modality default if absent)
  - `encoding_format`: "float" (default) | "base64"
  - `dimensions`: int (optional; matryoshka truncation; more than the
    model's native length is a 400)
  - `user`: str (optional; accepted for compat, ignored)

Response shape:
  {
    "object": "list",
    "data": [
      {"object": "embedding", "embedding": [...] | "base64...", "index": 0},
      ...
    ],
    "model": "...",
    "usage": {"prompt_tokens": N, "total_tokens": N}
  }
"""
from __future__ import annotations

import logging

from typing import Union

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from muse.core.registry import ModalityRegistry
from muse.modalities._common.inference import check_dimensions, check_text_batch, run_locked
from muse.modalities.embedding_text.codec import encode_embedding_list

logger = logging.getLogger(__name__)

MODALITY = "embedding/text"


# Finite caps (see text_classification/routes); higher because RAG
# ingestion legitimately sends thousands of inputs at a time. Read per
# request with config.get_positive.
_MAX_BATCH_KEY = "limits.embeddings_max_batch"
_MAX_CHARS_KEY = "limits.embeddings_max_chars_per_item"


class EmbeddingsRequest(BaseModel):
    # Union types in pydantic v2 accept str OR list[str].
    # We validate non-emptiness below.
    input: Union[str, list[str]]
    model: str | None = None
    encoding_format: str = Field(default="float", pattern="^(float|base64)$")
    dimensions: int | None = Field(default=None, ge=1, le=8192)
    user: str | None = None  # OpenAI compat; ignored

    @field_validator("input")
    @classmethod
    def _input_nonempty(cls, v):
        if isinstance(v, str):
            if not v:
                raise ValueError("input string cannot be empty")
        elif isinstance(v, list):
            if not v:
                raise ValueError("input list cannot be empty")
            if any(not isinstance(s, str) or not s for s in v):
                raise ValueError("input list must contain non-empty strings")
        return v


def build_router(registry: ModalityRegistry) -> APIRouter:
    router = APIRouter(prefix="/v1", tags=["embedding/text"])

    @router.post("/embeddings")
    async def embeddings(req: EmbeddingsRequest):
        items = [req.input] if isinstance(req.input, str) else req.input
        invalid = check_text_batch(
            items, max_batch_key=_MAX_BATCH_KEY, max_chars_key=_MAX_CHARS_KEY,
        )
        if invalid is not None:
            return invalid

        model = registry.get_or_404(MODALITY, req.model)
        if (too_many := check_dimensions(model, req.dimensions)) is not None:
            return too_many
        result = await run_locked(
            model, lambda: model.embed(req.input, dimensions=req.dimensions),
            label="embed", message="embedding backend failed; see server logs",
        )
        if isinstance(result, JSONResponse):
            return result

        return encode_embedding_list(
            result.embeddings, model_id=result.model_id,
            encoding_format=req.encoding_format,
            prompt_tokens=result.prompt_tokens,
        )

    return router
