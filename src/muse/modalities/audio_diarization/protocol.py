"""Protocol + dataclasses for the ``audio/diarization`` modality."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class DiarizationOptions:
    """Per-request options for ``audio/diarization``."""

    num_speakers: int | None = None
    min_speakers: int = 1
    max_speakers: int = 8
    min_segment_seconds: float = 0.3
    merge_gap_seconds: float = 0.5


@dataclass(frozen=True)
class SpeakerSegment:
    """One contiguous speaker turn with timestamps in seconds."""

    speaker: str
    start: float
    end: float


@dataclass
class DiarizationResult:
    """Output of an ``audio/diarization`` call."""

    segments: list[SpeakerSegment]
    speakers: list[str]
    duration_seconds: float
    model_id: str
    elapsed_ms: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class AudioDiarizationModel(Protocol):
    """Structural protocol satisfied by every ``audio/diarization`` backend."""

    model_id: str

    def diarize(
        self,
        audio: Any,
        sample_rate: int,
        options: DiarizationOptions | None = None,
    ) -> DiarizationResult:
        """Identify speaker turns (who spoke when) in ``audio``."""
        ...
