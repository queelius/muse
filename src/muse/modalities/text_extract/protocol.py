"""Protocol + dataclasses for the ``text/extract`` modality."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


DEFAULT_PII_LABELS: tuple[str, ...] = (
    "person",
    "email",
    "phone number",
    "address",
    "social security number",
    "credit card number",
    "bank account number",
    "date of birth",
    "ip address",
    "passport number",
)

DEFAULT_ENTITY_LABELS: tuple[str, ...] = (
    "person",
    "organization",
    "location",
    "date",
    "money",
    "email",
)


@dataclass(frozen=True)
class ExtractedEntity:
    """One extracted character span from input text."""

    text: str
    label: str
    start: int
    end: int
    score: float


@dataclass
class ExtractionResult:
    """Output of a ``text/extract`` call."""

    entities: list[ExtractedEntity]
    model_id: str
    elapsed_ms: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class TextExtractModel(Protocol):
    """Structural protocol satisfied by every ``text/extract`` backend."""

    model_id: str

    def extract(
        self,
        text: str,
        labels: list[str],
        *,
        threshold: float = 0.5,
        flat_ner: bool = True,
    ) -> ExtractionResult:
        """Extract labeled spans from ``text`` for the requested ``labels``."""
        ...
