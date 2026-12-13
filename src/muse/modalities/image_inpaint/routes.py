"""FastAPI router for ``POST /v1/images/inpaint`` (multipart/form-data)."""
from __future__ import annotations

import logging

from fastapi import APIRouter, File, Form, UploadFile
from fastapi.responses import JSONResponse, Response

from muse.core.errors import error_response
from muse.core.registry import ModalityRegistry
from muse.modalities._common.openapi import media_responses
from muse.modalities._common.fields import (
    FieldError,
    check_choice,
    check_range,
    field_error_response,
)
from muse.modalities._common.images import (
    close_decoded_images,
    read_and_decode_uploads,
)
from muse.modalities._common.inference import offload_call
from muse.modalities.image_inpaint.codec import encode_inpaint_result, png_bytes
from muse.modalities.image_inpaint.protocol import InpaintOptions

logger = logging.getLogger(__name__)

MODALITY = "image/inpaint"


def build_router(registry: ModalityRegistry) -> APIRouter:
    router = APIRouter(prefix="/v1/images", tags=[MODALITY])

    @router.post("/inpaint", responses=media_responses(
        "JSON or a PNG file for response_format=png.",
        binary=("image/png",),
    ))
    async def inpaint_route(
        image: UploadFile = File(...),
        mask: UploadFile = File(...),
        model: str | None = Form(None),
        mask_threshold: int = Form(127),
        dilate_mask: int = Form(0),
        invert_mask: bool = Form(False),
        response_format: str = Form("json"),
    ):
        fmt = (response_format or "").strip().lower()
        try:
            check_choice("response_format", fmt, ("json", "png"))
            check_range("mask_threshold", mask_threshold, 0, 255)
            check_range("dilate_mask", dilate_mask, 0, 64)
        except FieldError as e:
            return field_error_response(e)

        backend = registry.get_or_404(MODALITY, model)

        images, err = await read_and_decode_uploads([("image", image), ("mask", mask)])
        if err is not None:
            return err
        src_img, mask_img = images

        opts = InpaintOptions(
            mask_threshold=int(mask_threshold),
            dilate_mask=int(dilate_mask),
            invert_mask=bool(invert_mask),
        )

        def _call():
            result = backend.inpaint(src_img, mask_img, opts)
            try:
                if fmt == "png":
                    return png_bytes(result.image)
                return encode_inpaint_result(result, backend.model_id)
            finally:
                close_decoded_images([result.image])

        try:
            out = await offload_call(
                _call,
                lock=backend._inference_lock,
                inputs=[src_img, mask_img],
            )
        except ValueError as e:
            return error_response(400, "invalid_parameter", str(e))
        except Exception:  # noqa: BLE001
            logger.exception("inpaint failed")
            return error_response(
                500, "internal_error", "inpaint failed; see server logs",
            )

        if fmt == "png":
            return Response(content=out, media_type="image/png")
        return JSONResponse(content=out)

    return router
