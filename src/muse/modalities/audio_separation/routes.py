"""FastAPI router for ``POST /v1/audio/separate`` (multipart/form-data)."""
from __future__ import annotations

import logging
import math

from fastapi import APIRouter, File, Form, UploadFile
from fastapi.responses import JSONResponse, Response

from muse.core import config
from muse.core.errors import error_response
from muse.core.registry import ModalityRegistry
from muse.modalities._common.openapi import media_responses
from muse.modalities._common.audio_decode import AudioDecodeError
from muse.modalities._common.inference import offload_call
from muse.modalities._common.uploads import read_upload
from muse.modalities.audio_separation.codec import (
    ALLOWED_OUTPUT_FORMATS,
    ALLOWED_RESPONSE_FORMATS,
    decode_audio_bytes,
    encode_separation_result,
    encode_stem_bytes,
)
from muse.modalities.audio_separation.protocol import SeparationOptions

logger = logging.getLogger(__name__)

MODALITY = "audio/separation"


def _max_upload_bytes() -> int:
    return int(config.get_positive("server.max_request_body_mb")) * 1024 * 1024


def _parse_stems_param(raw: str | None) -> tuple[str, ...] | None:
    if raw is None or not str(raw).strip():
        return None
    parts = [p.strip().lower() for p in str(raw).split(",") if p.strip()]
    if not parts:
        return None
    return tuple(dict.fromkeys(parts))


def build_router(registry: ModalityRegistry) -> APIRouter:
    router = APIRouter(prefix="/v1/audio", tags=[MODALITY])

    @router.post("/separate", responses=media_responses(
        "JSON or one stem in the selected output_format for response_format=audio.",
        binary=("audio/wav", "audio/flac"),
    ))
    async def separate_audio_route(
        file: UploadFile = File(...),
        model: str | None = Form(None),
        stems: str | None = Form(None),
        shifts: int = Form(1),
        overlap: float = Form(0.25),
        output_format: str = Form("wav"),
        response_format: str = Form("json"),
    ):
        out_fmt = (output_format or "wav").strip().lower()
        resp_fmt = (response_format or "json").strip().lower()
        if out_fmt not in ALLOWED_OUTPUT_FORMATS:
            return error_response(
                400, "invalid_parameter",
                f"output_format must be one of {list(ALLOWED_OUTPUT_FORMATS)}",
            )
        if resp_fmt not in ALLOWED_RESPONSE_FORMATS:
            return error_response(
                400, "invalid_parameter",
                f"response_format must be one of {list(ALLOWED_RESPONSE_FORMATS)}",
            )
        if not (0 <= shifts <= 10):
            return error_response(400, "invalid_parameter", "shifts must be in [0, 10]")
        if not math.isfinite(overlap) or not (0.05 <= overlap <= 0.75):
            return error_response(400, "invalid_parameter", "overlap must be in [0.05, 0.75]")

        requested_stems = _parse_stems_param(stems)
        if resp_fmt == "audio" and (requested_stems is None or len(requested_stems) != 1):
            return error_response(
                400, "invalid_parameter",
                "response_format='audio' requires selecting exactly one stem (e.g. stems='vocals' or stems='instrumental')",
            )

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

        opts = SeparationOptions(
            stems=requested_stems,
            shifts=int(shifts),
            overlap=float(overlap),
        )

        def _call():
            samples, sr = decode_audio_bytes(raw)
            result = backend.separate(samples, sr, opts)
            if resp_fmt == "audio":
                stem_name = next(iter(result.stems))
                return encode_stem_bytes(result.stems[stem_name], result.sample_rate, fmt=out_fmt)
            return encode_separation_result(
                result, output_format=out_fmt, model_id=backend.model_id,
            )

        try:
            out = await offload_call(_call, lock=backend._inference_lock)
        except AudioDecodeError as exc:
            return error_response(415, "unsupported_media_type", str(exc))
        except ValueError as exc:
            return error_response(400, "invalid_parameter", str(exc))
        except Exception:  # noqa: BLE001
            logger.exception("audio separation failed")
            return error_response(
                500, "internal_error", "audio separation failed; see server logs",
            )

        if resp_fmt == "audio":
            audio_bytes, mime = out
            return Response(content=audio_bytes, media_type=mime)
        return JSONResponse(content=out)

    return router
