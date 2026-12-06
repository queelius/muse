"""HTTP client for ``POST /v1/audio/diarize``."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import requests

from muse.modalities._common.client import resolve_server_url


def _as_bytes(source: bytes | str | Path) -> tuple[str, bytes]:
    if isinstance(source, (bytes, bytearray)):
        return "audio.wav", bytes(source)
    p = Path(source)
    return p.name, p.read_bytes()


class AudioDiarizationClient:
    """Minimal HTTP client for the ``audio/diarization`` modality."""

    def __init__(
        self,
        server_url: str | None = None,
        *,
        timeout: float = 300.0,
    ) -> None:
        self.server_url = resolve_server_url(server_url)
        self._timeout = timeout

    def diarize(
        self,
        audio: bytes | str | Path,
        *,
        model: str | None = None,
        num_speakers: int | None = None,
        min_speakers: int = 1,
        max_speakers: int = 8,
        min_segment_seconds: float = 0.3,
        merge_gap_seconds: float = 0.5,
    ) -> dict[str, Any]:
        fname, raw = _as_bytes(audio)
        data: dict[str, Any] = {
            "min_speakers": str(int(min_speakers)),
            "max_speakers": str(int(max_speakers)),
            "min_segment_seconds": str(float(min_segment_seconds)),
            "merge_gap_seconds": str(float(merge_gap_seconds)),
        }
        if num_speakers is not None:
            data["num_speakers"] = str(int(num_speakers))
        if model is not None:
            data["model"] = model
        resp = requests.post(
            f"{self.server_url}/v1/audio/diarize",
            files={"file": (fname, raw, "audio/wav")},
            data=data,
            timeout=self._timeout,
        )
        resp.raise_for_status()
        return resp.json()
