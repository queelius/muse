"""FastAPI router for ``POST /v1/audio/diarize`` (multipart/form-data)."""
from __future__ import annotations

import logging
import math

from fastapi import APIRouter, File, Form, UploadFile
from fastapi.responses import JSONResponse

from muse.core import config
from muse.core.errors import error_response
from muse.core.registry import ModalityRegistry
from muse.modalities._common.audio_decode import AudioDecodeError
from muse.modalities._common.inference import offload_call
from muse.modalities._common.uploads import read_upload
from muse.modalities.audio_diarization.codec import (
    decode_audio_bytes,
    encode_diarization_result,
)
from muse.modalities.audio_diarization.protocol import DiarizationOptions

logger = logging.getLogger(__name__)

MODALITY = "audio/diarization"


def _max_upload_bytes() -> int:
    return int(config.get_positive("server.max_request_body_mb")) * 1024 * 1024


def build_router(registry: ModalityRegistry) -> APIRouter:
    router = APIRouter(prefix="/v1/audio", tags=[MODALITY])

    @router.post("/diarize")
    async def diarize_audio_route(
        file: UploadFile = File(...),
        model: str | None = Form(None),
        num_speakers: int | None = Form(None),
        min_speakers: int = Form(1),
        max_speakers: int = Form(8),
        min_segment_seconds: float = Form(0.3),
        merge_gap_seconds: float = Form(0.5),
    ):
        if num_speakers is not None and not (1 <= num_speakers <= 20):
            return error_response(400, "invalid_parameter", "num_speakers must be in [1, 20]")
        if not (1 <= min_speakers <= 20):
            return error_response(400, "invalid_parameter", "min_speakers must be in [1, 20]")
        if not (1 <= max_speakers <= 20):
            return error_response(400, "invalid_parameter", "max_speakers must be in [1, 20]")
        if min_speakers > max_speakers:
            return error_response(400, "invalid_parameter", "min_speakers must be <= max_speakers")
        if not math.isfinite(min_segment_seconds) or not (0.1 <= min_segment_seconds <= 10.0):
            return error_response(400, "invalid_parameter", "min_segment_seconds must be in [0.1, 10.0]")
        if not math.isfinite(merge_gap_seconds) or not (0.0 <= merge_gap_seconds <= 5.0):
            return error_response(400, "invalid_parameter", "merge_gap_seconds must be in [0.0, 5.0]")

        backend = registry.get_or_404(MODALITY, model)

        max_bytes = _max_upload_bytes()
        max_mb = max_bytes // (1024 * 1024)
        raw = await read_upload(
            file,
            max_bytes=max_bytes,
            limit=f"MUSE_MAX_REQUEST_BODY_MB={max_mb}",
        )
        if isinstance(raw, JSONResponse):
            return raw

        opts = DiarizationOptions(
            num_speakers=num_speakers,
            min_speakers=int(min_speakers),
            max_speakers=int(max_speakers),
            min_segment_seconds=float(min_segment_seconds),
            merge_gap_seconds=float(merge_gap_seconds),
        )

        def _call():
            samples, sr = decode_audio_bytes(raw)
            result = backend.diarize(samples, sr, opts)
            return encode_diarization_result(result, model_id=backend.model_id)

        try:
            out = await offload_call(_call, lock=backend._inference_lock)
        except AudioDecodeError as exc:
            return error_response(415, "unsupported_media_type", str(exc))
        except ValueError as exc:
            return error_response(400, "invalid_parameter", str(exc))
        except Exception:  # noqa: BLE001
            logger.exception("audio diarization failed")
            return error_response(
                500, "internal_error", "audio diarization failed; see server logs",
            )

        return JSONResponse(content=out)

    return router
