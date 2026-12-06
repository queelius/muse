"""HTTP client for ``POST /v1/documents/parse``."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import requests

from muse.modalities._common.client import resolve_server_url, upload_bytes


class DocumentParseClient:
    """Minimal HTTP client for the ``document/parse`` modality."""

    def __init__(
        self,
        server_url: str | None = None,
        *,
        timeout: float = 300.0,
    ) -> None:
        self.server_url = resolve_server_url(server_url)
        self._timeout = timeout

    def parse(
        self,
        document: bytes | str | Path | Any,
        *,
        model: str | None = None,
        filename: str = "document.pdf",
        output_format: str = "markdown",
        ocr: bool | None = None,
        formula_enrichment: bool | None = None,
        max_pages: int | None = None,
    ) -> dict[str, Any]:
        """Parse a PDF document and return the JSON response payload."""
        raw = upload_bytes(document, kind="document", allow_pil=False)
        if isinstance(document, (str, Path)):
            filename = Path(document).name or filename
        files = {"file": (filename, raw, "application/pdf")}
        data: dict[str, Any] = {"output_format": output_format}
        if model is not None:
            data["model"] = model
        if ocr is not None:
            data["ocr"] = "true" if ocr else "false"
        if formula_enrichment is not None:
            data["formula_enrichment"] = "true" if formula_enrichment else "false"
        if max_pages is not None:
            data["max_pages"] = str(int(max_pages))

        resp = requests.post(
            f"{self.server_url}/v1/documents/parse",
            files=files,
            data=data,
            timeout=self._timeout,
        )
        resp.raise_for_status()
        return resp.json()
