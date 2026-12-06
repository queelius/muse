"""Protocol + dataclasses for the ``audio/separation`` modality."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class SeparationOptions:
    """Per-request options for ``audio/separation``."""

    stems: tuple[str, ...] | None = None
    shifts: int = 1
    overlap: float = 0.25


@dataclass
class SeparationResult:
    """Output of an ``audio/separation`` call.

    ``stems`` maps stem name (e.g. ``"vocals"``, ``"drums"``, ``"bass"``,
    ``"other"``, or ``"instrumental"``) to float32 PCM arrays in ``[-1, 1]``
    with shape ``(samples,)`` or ``(samples, channels)``.
    """

    stems: dict[str, Any]
    sample_rate: int
    available_stems: list[str]
    duration_seconds: float
    model_id: str
    elapsed_ms: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class AudioSeparationModel(Protocol):
    """Structural protocol satisfied by every ``audio/separation`` backend."""

    model_id: str

    def separate(
        self,
        audio: Any,
        sample_rate: int,
        options: SeparationOptions | None = None,
    ) -> SeparationResult:
        """Separate ``audio`` (float32 PCM) into named stem waveforms."""
        ...
