"""Modality-agnostic compute pricing powered by Muse's ``X-Muse-*`` headers.

Charges ``base_usd + per_compute_second_usd * (forward_ms / 1000)`` ONLY on
successful (``2xx``) responses. Cold-load wait (``X-Muse-Load-Ms``) is never
billed to callers.
"""
from __future__ import annotations

from dataclasses import dataclass

from ledger import usd_to_microcents


@dataclass(frozen=True)
class ModalityPrice:
    base_usd: float
    per_compute_second_usd: float


DEFAULT_PRICE = ModalityPrice(base_usd=0.0010, per_compute_second_usd=0.0005)

MODALITY_PRICING: dict[str, ModalityPrice] = {
    "chat/completion": ModalityPrice(base_usd=0.0002, per_compute_second_usd=0.0004),
    "embedding/text": ModalityPrice(base_usd=0.0001, per_compute_second_usd=0.0002),
    "text/extract": ModalityPrice(base_usd=0.0005, per_compute_second_usd=0.0004),
    "text/classification": ModalityPrice(base_usd=0.0002, per_compute_second_usd=0.0003),
    "text/translation": ModalityPrice(base_usd=0.0003, per_compute_second_usd=0.0003),
    "document/parse": ModalityPrice(base_usd=0.0040, per_compute_second_usd=0.0008),
    "image/generation": ModalityPrice(base_usd=0.0050, per_compute_second_usd=0.0015),
    "image/inpaint": ModalityPrice(base_usd=0.0030, per_compute_second_usd=0.0010),
    "image/matting": ModalityPrice(base_usd=0.0020, per_compute_second_usd=0.0008),
    "image/upscale": ModalityPrice(base_usd=0.0030, per_compute_second_usd=0.0010),
    "audio/speech": ModalityPrice(base_usd=0.0010, per_compute_second_usd=0.0006),
    "audio/transcription": ModalityPrice(base_usd=0.0010, per_compute_second_usd=0.0006),
    "audio/separation": ModalityPrice(base_usd=0.0040, per_compute_second_usd=0.0010),
    "audio/diarization": ModalityPrice(base_usd=0.0030, per_compute_second_usd=0.0008),
    "audio/generation": ModalityPrice(base_usd=0.0060, per_compute_second_usd=0.0015),
    "video/generation": ModalityPrice(base_usd=0.0200, per_compute_second_usd=0.0030),
    "3d/generation": ModalityPrice(base_usd=0.0150, per_compute_second_usd=0.0025),
}


def compute_cost_microcents(
    *,
    modality: str,
    status_code: int,
    forward_ms: float,
) -> int:
    """Return integer microcents to bill for one completed Muse request."""
    if not (200 <= int(status_code) < 300):
        return 0
    rule = MODALITY_PRICING.get(modality, DEFAULT_PRICE)
    compute_s = max(0.0, float(forward_ms)) / 1000.0
    usd = rule.base_usd + rule.per_compute_second_usd * compute_s
    return max(1, usd_to_microcents(usd))


def pricing_table() -> dict[str, dict[str, float]]:
    out = {
        mod: {
            "base_usd": rule.base_usd,
            "per_compute_second_usd": rule.per_compute_second_usd,
        }
        for mod, rule in sorted(MODALITY_PRICING.items())
    }
    out["_default"] = {
        "base_usd": DEFAULT_PRICE.base_usd,
        "per_compute_second_usd": DEFAULT_PRICE.per_compute_second_usd,
    }
    return out


def affordable_seconds(modality: str, credit: int) -> float:
    rule = MODALITY_PRICING.get(modality, DEFAULT_PRICE)
    return max(0.0, (credit - usd_to_microcents(rule.base_usd)) /
               usd_to_microcents(rule.per_compute_second_usd))
