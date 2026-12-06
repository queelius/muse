"""Protocol + dataclasses for the document/parse modality."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


class InvalidDocumentError(ValueError):
    """Raised when an uploaded document is unreadable, corrupt, encrypted, or exceeds limits."""


@dataclass
class DocumentParseResult:
    """Output of a document/parse call.

    ``markdown`` holds the full extracted document as Markdown (with LaTeX
    formulas and Markdown tables when supported by the backend). ``text``
    defaults to ``markdown`` when the backend does not produce a separate
    plain-text view.
    """

    markdown: str
    page_count: int
    model_id: str
    elapsed_ms: int = 0
    text: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class DocumentParseModel(Protocol):
    """Structural protocol satisfied by every document/parse backend."""

    model_id: str

    def parse(
        self,
        document: bytes,
        *,
        filename: str = "document.pdf",
        output_format: str = "markdown",
        ocr: bool | None = None,
        formula_enrichment: bool | None = None,
        max_pages: int | None = None,
    ) -> DocumentParseResult:
        """Parse ``document`` bytes into structured Markdown/text and metadata."""
        ...
