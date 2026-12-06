"""HTTP client for ``/v1/text/extract`` and ``/v1/text/redact``."""
from __future__ import annotations

from typing import Any

import requests

from muse.modalities._common.client import resolve_server_url


class TextExtractClient:
    """Minimal HTTP client for the ``text/extract`` modality."""

    def __init__(
        self,
        server_url: str | None = None,
        *,
        timeout: float = 120.0,
    ) -> None:
        self.server_url = resolve_server_url(server_url)
        self._timeout = timeout

    def extract(
        self,
        text: str,
        *,
        labels: list[str] | None = None,
        model: str | None = None,
        threshold: float = 0.5,
        flat_ner: bool = True,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "text": text,
            "threshold": float(threshold),
            "flat_ner": bool(flat_ner),
        }
        if labels is not None:
            payload["labels"] = list(labels)
        if model is not None:
            payload["model"] = model
        resp = requests.post(
            f"{self.server_url}/v1/text/extract",
            json=payload,
            timeout=self._timeout,
        )
        resp.raise_for_status()
        return resp.json()

    def redact(
        self,
        text: str,
        *,
        labels: list[str] | None = None,
        replacement: str = "[{LABEL}]",
        model: str | None = None,
        threshold: float = 0.5,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "text": text,
            "replacement": replacement,
            "threshold": float(threshold),
        }
        if labels is not None:
            payload["labels"] = list(labels)
        if model is not None:
            payload["model"] = model
        resp = requests.post(
            f"{self.server_url}/v1/text/redact",
            json=payload,
            timeout=self._timeout,
        )
        resp.raise_for_status()
        return resp.json()
