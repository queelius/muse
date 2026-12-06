"""Protocol + dataclasses for the ``image/inpaint`` modality."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class InpaintOptions:
    """Per-request options for ``image/inpaint``."""

    mask_threshold: int = 127
    dilate_mask: int = 0
    invert_mask: bool = False


@dataclass
class InpaintResult:
    """Output of an ``image/inpaint`` call."""

    image: Any
    width: int
    height: int
    masked_fraction: float
    model_id: str
    elapsed_ms: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class ImageInpaintModel(Protocol):
    """Structural protocol satisfied by every ``image/inpaint`` backend."""

    model_id: str

    def inpaint(
        self,
        image: Any,
        mask: Any,
        options: InpaintOptions | None = None,
    ) -> InpaintResult:
        """Inpaint masked regions of ``image`` (white/non-zero in ``mask``)."""
        ...
