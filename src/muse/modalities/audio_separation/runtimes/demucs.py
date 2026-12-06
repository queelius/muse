"""Hybrid Transformer Demucs v4 runtime for ``audio/separation``.

Runs ``demucs.pretrained.get_model`` + ``demucs.apply.apply_model`` on GPU or CPU
using float32 PCM input (decoded by Muse's own WAV/soundfile codec, avoiding any
``torchaudio`` backend fragility). Supports selecting individual stems as well as
``instrumental`` (alias for ``no_vocals``) and ``no_<stem>`` complement mixes.
"""
from __future__ import annotations

import logging
import math
import time
from typing import Any

from muse.core.runtime_helpers import (
    LoadTimer,
    select_device,
    set_inference_mode,
)
from muse.modalities.audio_separation.protocol import (
    SeparationOptions,
    SeparationResult,
)

logger = logging.getLogger(__name__)

# Deferred-import sentinels (patched by unit tests).
torch: Any = None
np: Any = None
scipy_signal: Any = None
demucs_get_model: Any = None
demucs_apply_model: Any = None


def _ensure_deps() -> None:
    global torch, np, scipy_signal, demucs_get_model, demucs_apply_model
    if torch is None:
        try:
            import torch as _torch  # noqa: PLC0415
            torch = _torch
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "DemucsSeparationModel requires torch; run `muse pull demucs-htdemucs`"
            ) from exc
    if np is None:
        try:
            import numpy as _np  # noqa: PLC0415
            np = _np
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "DemucsSeparationModel requires numpy; run `muse pull demucs-htdemucs`"
            ) from exc
    if scipy_signal is None:
        try:
            from scipy import signal as _signal  # noqa: PLC0415
            scipy_signal = _signal
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "DemucsSeparationModel requires scipy; run `muse pull demucs-htdemucs`"
            ) from exc
    if demucs_get_model is None or demucs_apply_model is None:
        try:
            from demucs.apply import apply_model as _apply_model  # noqa: PLC0415
            from demucs.pretrained import get_model as _get_model  # noqa: PLC0415
            demucs_get_model = _get_model
            demucs_apply_model = _apply_model
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "DemucsSeparationModel requires demucs; run `muse pull demucs-htdemucs`"
            ) from exc


def _resample_if_needed(audio: Any, src_sr: int, dst_sr: int) -> Any:
    """Resample ``(samples, channels)`` float32 audio using polyphase filtering."""
    if src_sr == dst_sr:
        return audio
    g = math.gcd(int(src_sr), int(dst_sr))
    up = int(dst_sr) // g
    down = int(src_sr) // g
    return scipy_signal.resample_poly(audio, up, down, axis=0).astype(np.float32)


def _select_stems(
    all_stems: dict[str, Any],
    requested: tuple[str, ...] | None,
) -> dict[str, Any]:
    if not requested:
        return dict(all_stems)

    available = list(all_stems.keys())
    out: dict[str, Any] = {}
    for name in requested:
        key = name.strip().lower()
        if key in all_stems:
            out[key] = all_stems[key]
        elif key == "instrumental":
            others = [v for k, v in all_stems.items() if k != "vocals"]
            if not others:
                raise ValueError(f"model has no non-vocal stems; available={available}")
            mix = np.sum(others, axis=0)
            out["instrumental"] = np.clip(mix, -1.0, 1.0).astype(np.float32)
        elif key.startswith("no_") and key[3:] in all_stems:
            excluded = key[3:]
            others = [v for k, v in all_stems.items() if k != excluded]
            mix = np.sum(others, axis=0)
            out[key] = np.clip(mix, -1.0, 1.0).astype(np.float32)
        else:
            raise ValueError(
                f"unknown stem {name!r}; available stems: {available} "
                "(plus 'instrumental' and 'no_<stem>')"
            )
    return out


class DemucsSeparationModel:
    """Audio stem separation powered by Hybrid Transformer Demucs v4."""

    def __init__(
        self,
        *,
        demucs_model: str = "htdemucs",
        device: str = "auto",
        model_id: str = "demucs-htdemucs",
        **_: Any,
    ) -> None:
        _ensure_deps()
        self.model_id = model_id
        self._demucs_model_name = demucs_model
        self._device = select_device(device, torch_module=torch)
        with LoadTimer(model_id, logger):
            model = demucs_get_model(demucs_model)
            if hasattr(model, "to"):
                model = model.to(self._device)
            set_inference_mode(model)
            self._model = model
        self._sample_rate = int(getattr(model, "samplerate", 44100))
        self._audio_channels = int(getattr(model, "audio_channels", 2))
        self._sources = [str(s) for s in getattr(model, "sources", ["drums", "bass", "other", "vocals"])]

    def separate(
        self,
        audio: Any,
        sample_rate: int,
        options: SeparationOptions | None = None,
    ) -> SeparationResult:
        opts = options or SeparationOptions()
        t0 = time.perf_counter()

        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.shape[0] == 0:
            raise ValueError("audio input is empty")

        # Match model channel count (usually stereo=2).
        if arr.shape[1] == 1 and self._audio_channels == 2:
            arr = np.repeat(arr, 2, axis=1)
        elif arr.shape[1] > self._audio_channels:
            arr = arr[:, : self._audio_channels]

        arr = _resample_if_needed(arr, int(sample_rate), self._sample_rate)
        duration_seconds = float(arr.shape[0]) / float(self._sample_rate)

        # Normalize mixture as Demucs expects, then restore amplitude after separation.
        mix_t = torch.from_numpy(np.ascontiguousarray(arr.T)).to(
            device=self._device, dtype=torch.float32,
        )  # [C, T]
        ref = mix_t.mean(0)
        ref_mean = ref.mean()
        ref_std = ref.std()
        eps = 1e-8
        norm_t = (mix_t - ref_mean) / (ref_std + eps)

        with torch.inference_mode():
            estimates = demucs_apply_model(
                self._model,
                norm_t[None, ...],  # [1, C, T]
                device=self._device,
                shifts=int(opts.shifts),
                split=True,
                overlap=float(opts.overlap),
                progress=False,
            )[0]  # [S, C, T]
        estimates = estimates * (ref_std + eps) + ref_mean
        est_np = estimates.detach().to("cpu").numpy()

        all_stems: dict[str, Any] = {}
        for idx, name in enumerate(self._sources):
            stem_wav = np.clip(est_np[idx].T, -1.0, 1.0).astype(np.float32)  # [T, C]
            all_stems[name] = stem_wav

        selected = _select_stems(all_stems, opts.stems)
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return SeparationResult(
            stems=selected,
            sample_rate=self._sample_rate,
            available_stems=list(self._sources),
            duration_seconds=duration_seconds,
            model_id=self.model_id,
            elapsed_ms=elapsed_ms,
            metadata={
                "device": self._device,
                "demucs_model": self._demucs_model_name,
                "shifts": int(opts.shifts),
            },
        )
