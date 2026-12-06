"""Wire serialization helpers for ``image/inpaint``."""
from __future__ import annotations

import base64
import io
import secrets
from typing import Any

from muse.modalities.image_inpaint.protocol import InpaintResult


def png_bytes(image: Any) -> bytes:
    """Encode a PIL Image (or array) to PNG bytes."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def encode_inpaint_result(result: InpaintResult, model_id: str | None = None) -> dict[str, Any]:
    raw = png_bytes(result.image)
    b64 = base64.b64encode(raw).decode("ascii")
    return {
        "id": f"inp-{secrets.token_hex(12)}",
        "object": "image.inpaint",
        "model": model_id or result.model_id,
        "width": int(result.width),
        "height": int(result.height),
        "masked_fraction": round(float(result.masked_fraction), 6),
        "elapsed_ms": int(result.elapsed_ms),
        "data": [{"b64_json": b64}],
        "metadata": dict(result.metadata or {}),
    }
