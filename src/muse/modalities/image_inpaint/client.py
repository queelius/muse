"""HTTP client for ``POST /v1/images/inpaint``."""
from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import requests

from muse.modalities._common.client import resolve_server_url


def _as_bytes(source: bytes | str | Path) -> tuple[str, bytes]:
    if isinstance(source, (bytes, bytearray)):
        return "image.png", bytes(source)
    p = Path(source)
    return p.name, p.read_bytes()


class InpaintClient:
    """Minimal HTTP client for the ``image/inpaint`` modality."""

    def __init__(
        self,
        server_url: str | None = None,
        *,
        timeout: float = 120.0,
    ) -> None:
        self.server_url = resolve_server_url(server_url)
        self._timeout = timeout

    def inpaint(
        self,
        image: bytes | str | Path,
        mask: bytes | str | Path,
        *,
        model: str | None = None,
        mask_threshold: int = 127,
        dilate_mask: int = 0,
        invert_mask: bool = False,
        response_format: str = "json",
    ) -> dict[str, Any] | bytes:
        img_name, img_bytes = _as_bytes(image)
        mask_name, mask_bytes = _as_bytes(mask)
        data: dict[str, Any] = {
            "mask_threshold": str(int(mask_threshold)),
            "dilate_mask": str(int(dilate_mask)),
            "invert_mask": "true" if invert_mask else "false",
            "response_format": response_format,
        }
        if model is not None:
            data["model"] = model
        resp = requests.post(
            f"{self.server_url}/v1/images/inpaint",
            files={
                "image": (img_name, img_bytes, "image/png"),
                "mask": (mask_name, mask_bytes, "image/png"),
            },
            data=data,
            timeout=self._timeout,
        )
        resp.raise_for_status()
        if response_format == "png":
            return resp.content
        return resp.json()

    def inpaint_to_bytes(
        self,
        image: bytes | str | Path,
        mask: bytes | str | Path,
        **kwargs: Any,
    ) -> bytes:
        out = self.inpaint(image, mask, response_format="json", **kwargs)
        assert isinstance(out, dict)
        return base64.b64decode(out["data"][0]["b64_json"])
