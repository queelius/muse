"""HTTP client for ``POST /v1/audio/separate``."""
from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import requests

from muse.modalities._common.client import resolve_server_url


def _as_bytes(source: bytes | str | Path) -> tuple[str, bytes]:
    if isinstance(source, (bytes, bytearray)):
        return "audio.wav", bytes(source)
    p = Path(source)
    return p.name, p.read_bytes()


class AudioSeparationClient:
    """Minimal HTTP client for the ``audio/separation`` modality."""

    def __init__(
        self,
        server_url: str | None = None,
        *,
        timeout: float = 300.0,
    ) -> None:
        self.server_url = resolve_server_url(server_url)
        self._timeout = timeout

    def separate(
        self,
        audio: bytes | str | Path,
        *,
        stems: list[str] | str | None = None,
        model: str | None = None,
        shifts: int = 1,
        overlap: float = 0.25,
        output_format: str = "wav",
        response_format: str = "json",
    ) -> dict[str, Any] | bytes:
        fname, raw = _as_bytes(audio)
        data: dict[str, Any] = {
            "shifts": str(int(shifts)),
            "overlap": str(float(overlap)),
            "output_format": output_format,
            "response_format": response_format,
        }
        if stems is not None:
            data["stems"] = stems if isinstance(stems, str) else ",".join(stems)
        if model is not None:
            data["model"] = model
        resp = requests.post(
            f"{self.server_url}/v1/audio/separate",
            files={"file": (fname, raw, "audio/wav")},
            data=data,
            timeout=self._timeout,
        )
        resp.raise_for_status()
        if response_format == "audio":
            return resp.content
        return resp.json()

    def separate_to_bytes(
        self,
        audio: bytes | str | Path,
        **kwargs: Any,
    ) -> dict[str, bytes]:
        out = self.separate(audio, response_format="json", **kwargs)
        assert isinstance(out, dict)
        return {
            item["name"]: base64.b64decode(item["b64_audio"])
            for item in out.get("stems", [])
        }
