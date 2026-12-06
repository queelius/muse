"""Wire serialization and span-safe PII redaction helpers for ``text/extract``."""
from __future__ import annotations

import re
import secrets
from typing import Any

from muse.modalities.text_extract.protocol import ExtractedEntity, ExtractionResult

_LABEL_TOKEN_RE = re.compile(r"[^A-Za-z0-9]+")


def _format_label_token(label: str) -> str:
    cleaned = _LABEL_TOKEN_RE.sub("_", str(label or "ENTITY").strip()).strip("_")
    return (cleaned or "ENTITY").upper()


def resolve_non_overlapping_spans(entities: list[ExtractedEntity]) -> list[ExtractedEntity]:
    """Select non-overlapping spans, preferring higher-scoring then longer spans."""
    if not entities:
        return []
    ranked = sorted(
        entities,
        key=lambda e: (-float(e.score), -(int(e.end) - int(e.start)), int(e.start)),
    )
    chosen: list[ExtractedEntity] = []
    for cand in ranked:
        if cand.start < 0 or cand.end <= cand.start:
            continue
        if any(not (cand.end <= kept.start or cand.start >= kept.end) for kept in chosen):
            continue
        chosen.append(cand)
    chosen.sort(key=lambda e: (e.start, e.end))
    return chosen


def apply_redactions(
    text: str,
    entities: list[ExtractedEntity],
    *,
    replacement: str = "[{LABEL}]",
) -> tuple[str, list[ExtractedEntity]]:
    """Replace detected entity spans in ``text`` without corrupting offsets.

    Supported ``replacement`` styles:
      - ``"[{LABEL}]"`` (default): replaces with e.g. ``[PERSON]``, ``[EMAIL]``.
      - ``"mask"``: replaces with ``*`` matching the span length.
      - Any other literal string (e.g. ``"[REDACTED]"``), with optional
        ``{LABEL}`` or ``{label}`` placeholders interpolated.
    """
    non_overlapping = resolve_non_overlapping_spans(entities)
    if not non_overlapping:
        return text, []

    pieces: list[str] = []
    cursor = 0
    for ent in non_overlapping:
        start = max(cursor, min(ent.start, len(text)))
        end = max(start, min(ent.end, len(text)))
        pieces.append(text[cursor:start])
        if replacement == "mask":
            pieces.append("*" * max(1, end - start))
        else:
            token = _format_label_token(ent.label)
            pieces.append(
                replacement.replace("{LABEL}", token).replace("{label}", ent.label)
            )
        cursor = end
    pieces.append(text[cursor:])
    return "".join(pieces), non_overlapping


def _entity_dict(ent: ExtractedEntity) -> dict[str, Any]:
    return {
        "text": ent.text,
        "label": ent.label,
        "start": int(ent.start),
        "end": int(ent.end),
        "score": round(float(ent.score), 4),
    }


def encode_extract_result(result: ExtractionResult) -> dict[str, Any]:
    return {
        "id": f"ext-{secrets.token_hex(12)}",
        "object": "text.extract",
        "model": result.model_id,
        "entities": [_entity_dict(e) for e in result.entities],
        "count": len(result.entities),
        "elapsed_ms": int(result.elapsed_ms),
        "metadata": dict(result.metadata or {}),
    }


def encode_redact_result(
    *,
    redacted_text: str,
    redacted_entities: list[ExtractedEntity],
    result: ExtractionResult,
) -> dict[str, Any]:
    return {
        "id": f"redact-{secrets.token_hex(12)}",
        "object": "text.redact",
        "model": result.model_id,
        "redacted_text": redacted_text,
        "redacted_count": len(redacted_entities),
        "entities": [_entity_dict(e) for e in redacted_entities],
        "elapsed_ms": int(result.elapsed_ms),
        "metadata": dict(result.metadata or {}),
    }
