"""GLiNER zero-shot NER & PII extraction runtime.

Handles arbitrary document lengths via overlapping character-window chunking
with exact global offset remapping and boundary deduplication, so multi-page
documents from ``document/parse`` extract cleanly without truncation.
"""
from __future__ import annotations

import logging
import time
from typing import Any

from muse.core.runtime_helpers import (
    LoadTimer,
    select_device,
    set_inference_mode,
)
from muse.modalities.text_extract.protocol import ExtractedEntity, ExtractionResult

logger = logging.getLogger(__name__)

# Deferred-import sentinels (patched by unit tests).
torch: Any = None
GLiNER: Any = None

_DEFAULT_CHUNK_CHARS = 1200
_DEFAULT_OVERLAP_CHARS = 200


def _ensure_deps() -> None:
    global torch, GLiNER
    if torch is None:
        try:
            import torch as _torch  # noqa: PLC0415
            torch = _torch
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "GlinerExtractModel requires torch and gliner; run `muse pull`"
            ) from exc
    if GLiNER is None:
        try:
            from gliner import GLiNER as _GLiNER  # noqa: PLC0415
            GLiNER = _GLiNER
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "GlinerExtractModel requires gliner; run `muse pull`"
            ) from exc


def _iter_text_chunks(
    text: str,
    *,
    chunk_chars: int = _DEFAULT_CHUNK_CHARS,
    overlap_chars: int = _DEFAULT_OVERLAP_CHARS,
) -> list[tuple[int, str]]:
    """Split long text into overlapping windows aligned to whitespace boundaries."""
    n = len(text)
    if n <= chunk_chars:
        return [(0, text)]
    chunks: list[tuple[int, str]] = []
    start = 0
    step_floor = max(1, chunk_chars - overlap_chars)
    while start < n:
        end = min(n, start + chunk_chars)
        if end < n:
            # Prefer splitting on a newline or space near the window end.
            split_at = text.rfind("\n", start + step_floor // 2, end)
            if split_at == -1:
                split_at = text.rfind(" ", start + step_floor // 2, end)
            if split_at > start:
                end = split_at
        chunks.append((start, text[start:end]))
        if end >= n:
            break
        next_start = max(start + 1, end - overlap_chars)
        # Snap next_start forward to a whitespace boundary so words aren't sliced.
        if next_start < n and not text[next_start - 1].isspace():
            ws = text.find(" ", next_start, end)
            if ws != -1 and ws + 1 < end:
                next_start = ws + 1
        start = next_start
    return chunks


class GlinerExtractModel:
    """Zero-shot NER and PII span extractor powered by GLiNER."""

    def __init__(
        self,
        *,
        hf_repo: str,
        local_dir: str | None = None,
        device: str = "auto",
        model_id: str = "gliner-multi-pii",
        chunk_chars: int = _DEFAULT_CHUNK_CHARS,
        **_: Any,
    ) -> None:
        _ensure_deps()
        self.model_id = model_id
        self._device = select_device(device, torch_module=torch)
        self._chunk_chars = max(256, int(chunk_chars))
        src = local_dir or hf_repo
        with LoadTimer(model_id, logger):
            if local_dir:
                try:
                    model = GLiNER.from_pretrained(src, local_files_only=True)
                except Exception:  # noqa: BLE001
                    # GLiNER checkpoints often omit the backbone tokenizer
                    # (e.g. microsoft/mdeberta-v3-base), which is fetched into
                    # the HF cache on first load and served offline thereafter.
                    model = GLiNER.from_pretrained(src, local_files_only=False)
            else:
                model = GLiNER.from_pretrained(src)
            if hasattr(model, "to"):
                model = model.to(self._device)
            set_inference_mode(model)
            self._model = model

    def extract(
        self,
        text: str,
        labels: list[str],
        *,
        threshold: float = 0.5,
        flat_ner: bool = True,
    ) -> ExtractionResult:
        t0 = time.perf_counter()
        if not text.strip():
            return ExtractionResult(
                entities=[],
                model_id=self.model_id,
                elapsed_ms=0,
                metadata={"chunks": 0, "device": self._device},
            )

        chunks = _iter_text_chunks(text, chunk_chars=self._chunk_chars)
        dedup: dict[tuple[int, int, str], ExtractedEntity] = {}
        for offset, chunk in chunks:
            raw_entities = self._model.predict_entities(
                chunk,
                labels,
                threshold=float(threshold),
                flat_ner=bool(flat_ner),
            )
            for item in raw_entities or ():
                start = int(item["start"]) + offset
                end = int(item["end"]) + offset
                label = str(item["label"])
                score = float(item.get("score", 1.0))
                span_text = text[start:end] if 0 <= start < end <= len(text) else str(item.get("text", ""))
                key = (start, end, label)
                prev = dedup.get(key)
                if prev is None or score > prev.score:
                    dedup[key] = ExtractedEntity(
                        text=span_text,
                        label=label,
                        start=start,
                        end=end,
                        score=score,
                    )

        entities = sorted(dedup.values(), key=lambda e: (e.start, e.end, -e.score))
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return ExtractionResult(
            entities=entities,
            model_id=self.model_id,
            elapsed_ms=elapsed_ms,
            metadata={"chunks": len(chunks), "device": self._device},
        )
