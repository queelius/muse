"""Ungated speaker diarization runtime: Silero VAD + WavLM-SV + cosine clustering.

Pipeline:
1. Mix input audio to mono float32 and resample to 16 kHz.
2. Run Silero VAD to find active speech intervals.
3. Slice long speech intervals into overlapping 1.6 s windows (0.8 s stride)
   so mid-utterance speaker turns are captured cleanly.
4. Extract L2-normalized speaker x-vectors with ``AutoModelForAudioXVector``
   (e.g. ``microsoft/wavlm-base-plus-sv``) under ``torch.inference_mode()``.
5. Cluster embeddings with agglomerative cosine clustering (exact
   ``num_speakers`` when specified, or automatic speaker count estimation
   bounded by ``[min_speakers, max_speakers]``).
6. Relabel speakers chronologically (``SPEAKER_00``, ``SPEAKER_01``, ...) and
   merge adjacent turns by the same speaker within ``merge_gap_seconds``.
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
from muse.modalities.audio_diarization.protocol import (
    DiarizationOptions,
    DiarizationResult,
    SpeakerSegment,
)

logger = logging.getLogger(__name__)

# Deferred-import sentinels (patched by unit tests).
torch: Any = None
np: Any = None
scipy_signal: Any = None
AutoFeatureExtractor: Any = None
AutoModelForAudioXVector: Any = None
silero_load_vad: Any = None
silero_get_speech_timestamps: Any = None
AgglomerativeClustering: Any = None
silhouette_score: Any = None

_TARGET_SR = 16000
_WINDOW_S = 1.6
_STEP_S = 0.8
_SINGLE_SPEAKER_DIST_THRESHOLD = 0.22


def _ensure_deps() -> None:
    global torch, np, scipy_signal
    global AutoFeatureExtractor, AutoModelForAudioXVector
    global silero_load_vad, silero_get_speech_timestamps
    global AgglomerativeClustering, silhouette_score

    if torch is None:
        try:
            import torch as _torch  # noqa: PLC0415
            torch = _torch
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "WavlmDiarizationModel requires torch; run `muse pull wavlm-diarize`"
            ) from exc
    if np is None:
        try:
            import numpy as _np  # noqa: PLC0415
            np = _np
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "WavlmDiarizationModel requires numpy; run `muse pull wavlm-diarize`"
            ) from exc
    if scipy_signal is None:
        try:
            from scipy import signal as _signal  # noqa: PLC0415
            scipy_signal = _signal
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "WavlmDiarizationModel requires scipy; run `muse pull wavlm-diarize`"
            ) from exc
    if AutoFeatureExtractor is None or AutoModelForAudioXVector is None:
        try:
            from transformers import (  # noqa: PLC0415
                AutoFeatureExtractor as _FE,
                AutoModelForAudioXVector as _Model,
            )
            AutoFeatureExtractor = _FE
            AutoModelForAudioXVector = _Model
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "WavlmDiarizationModel requires transformers; run `muse pull wavlm-diarize`"
            ) from exc
    if silero_load_vad is None or silero_get_speech_timestamps is None:
        try:
            from silero_vad import (  # noqa: PLC0415
                get_speech_timestamps as _gst,
                load_silero_vad as _load_vad,
            )
            silero_load_vad = _load_vad
            silero_get_speech_timestamps = _gst
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "WavlmDiarizationModel requires silero-vad; run `muse pull wavlm-diarize`"
            ) from exc
    if AgglomerativeClustering is None or silhouette_score is None:
        try:
            from sklearn.cluster import AgglomerativeClustering as _AC  # noqa: PLC0415
            from sklearn.metrics import silhouette_score as _sil  # noqa: PLC0415
            AgglomerativeClustering = _AC
            silhouette_score = _sil
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "WavlmDiarizationModel requires scikit-learn; run `muse pull wavlm-diarize`"
            ) from exc


def _to_mono_16k(audio: Any, sample_rate: int) -> Any:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    elif arr.ndim > 2:
        arr = arr.reshape(arr.shape[0], -1).mean(axis=1)
    if arr.size == 0:
        return arr
    if int(sample_rate) != _TARGET_SR:
        g = math.gcd(int(sample_rate), _TARGET_SR)
        up = _TARGET_SR // g
        down = int(sample_rate) // g
        arr = scipy_signal.resample_poly(arr, up, down).astype(np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _window_speech_spans(
    spans: list[tuple[float, float]],
    *,
    window_s: float = _WINDOW_S,
    step_s: float = _STEP_S,
) -> list[tuple[float, float]]:
    """Sub-window long speech spans so mid-utterance speaker changes resolve cleanly."""
    windows: list[tuple[float, float]] = []
    for start, end in spans:
        dur = end - start
        if dur <= window_s:
            windows.append((start, end))
            continue
        cur = start
        while cur < end:
            w_end = min(end, cur + window_s)
            if w_end - cur < 0.35 and windows and windows[-1][1] >= cur:
                # Extend previous window slightly rather than leaving a tiny stub.
                prev_s, _ = windows[-1]
                windows[-1] = (prev_s, end)
                break
            windows.append((cur, w_end))
            if w_end >= end:
                break
            cur += step_s
    return windows


def _cluster_embeddings(
    embs: Any,
    *,
    num_speakers: int | None,
    min_speakers: int,
    max_speakers: int,
) -> list[int]:
    n = int(embs.shape[0])
    if n <= 1:
        return [0] * n

    # L2-normalize rows for cosine similarity / distance.
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    norms = np.where(norms > 1e-8, norms, 1.0)
    normed = embs / norms

    if num_speakers is not None:
        k = max(1, min(int(num_speakers), n))
        if k == 1:
            return [0] * n
        model = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average")
        return [int(x) for x in model.fit_predict(normed)]

    lo = max(1, min(int(min_speakers), n))
    hi = max(lo, min(int(max_speakers), n))
    if lo == hi:
        if lo == 1:
            return [0] * n
        model = AgglomerativeClustering(n_clusters=lo, metric="cosine", linkage="average")
        return [int(x) for x in model.fit_predict(normed)]

    # Fast single-speaker check using maximum pairwise cosine distance.
    sim = np.clip(normed @ normed.T, -1.0, 1.0)
    max_dist = float(np.max(1.0 - sim))
    if lo == 1 and max_dist < _SINGLE_SPEAKER_DIST_THRESHOLD:
        return [0] * n

    best_labels: list[int] | None = None
    best_score = -2.0
    start_k = max(2, lo)
    end_k = min(hi, n - 1) if n > 2 else hi

    for k in range(start_k, end_k + 1):
        if k >= n:
            continue
        model = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average")
        labels = model.fit_predict(normed)
        if len(set(labels)) < 2:
            continue
        score = float(silhouette_score(normed, labels, metric="cosine"))
        if score > best_score:
            best_score = score
            best_labels = [int(x) for x in labels]

    if best_labels is None:
        if lo >= 2 and n >= 2:
            model = AgglomerativeClustering(n_clusters=min(lo, n), metric="cosine", linkage="average")
            return [int(x) for x in model.fit_predict(normed)]
        return [0] * n

    # If min_speakers allows 1 and the best split has weak cohesion, collapse to 1 speaker.
    if lo == 1 and best_score < 0.12:
        return [0] * n
    return best_labels


def _merge_and_relabel(
    windows: list[tuple[float, float]],
    raw_labels: list[int],
    *,
    merge_gap_seconds: float,
) -> tuple[list[SpeakerSegment], list[str]]:
    """Order speaker labels chronologically and merge adjacent turns."""
    if not windows:
        return [], []

    # Resolve overlapping sub-window timestamps cleanly by trimming overlaps at midpoint.
    ordered = sorted(zip(windows, raw_labels), key=lambda item: (item[0][0], item[0][1]))
    trimmed: list[tuple[float, float, int]] = []
    for (start, end), lbl in ordered:
        if trimmed:
            prev_s, prev_e, prev_lbl = trimmed[-1]
            if start < prev_e:
                if prev_lbl == lbl:
                    trimmed[-1] = (prev_s, max(prev_e, end), prev_lbl)
                    continue
                mid = (start + prev_e) / 2.0
                trimmed[-1] = (prev_s, mid, prev_lbl)
                start = mid
        if end > start:
            trimmed.append((start, end, lbl))

    # Merge consecutive same-speaker turns within merge_gap_seconds.
    merged: list[tuple[float, float, int]] = []
    for start, end, lbl in trimmed:
        if merged and merged[-1][2] == lbl and (start - merged[-1][1]) <= merge_gap_seconds:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end), lbl)
        else:
            merged.append((start, end, lbl))

    # Chronological speaker naming: first speaker heard becomes SPEAKER_00.
    label_map: dict[int, str] = {}
    segments: list[SpeakerSegment] = []
    for start, end, lbl in merged:
        if lbl not in label_map:
            label_map[lbl] = f"SPEAKER_{len(label_map):02d}"
        segments.append(SpeakerSegment(speaker=label_map[lbl], start=start, end=end))

    speakers = sorted(set(label_map.values()))
    return segments, speakers


class WavlmDiarizationModel:
    """Ungated speaker diarization using Silero VAD + WavLM-SV + cosine clustering."""

    def __init__(
        self,
        *,
        hf_repo: str,
        local_dir: str | None = None,
        device: str = "auto",
        model_id: str = "wavlm-diarize",
        **_: Any,
    ) -> None:
        _ensure_deps()
        self.model_id = model_id
        self._device = select_device(device, torch_module=torch)
        src = local_dir or hf_repo
        local_only = bool(local_dir)
        with LoadTimer(model_id, logger):
            self._feature_extractor = AutoFeatureExtractor.from_pretrained(
                src, local_files_only=local_only,
            )
            encoder = AutoModelForAudioXVector.from_pretrained(
                src, local_files_only=local_only,
            )
            if hasattr(encoder, "to"):
                encoder = encoder.to(self._device)
            set_inference_mode(encoder)
            self._encoder = encoder
            self._vad = silero_load_vad()

    def _embed_windows(self, wav_16k: Any, windows: list[tuple[float, float]]) -> Any:
        vecs: list[Any] = []
        min_samples = int(0.25 * _TARGET_SR)
        for start_s, end_s in windows:
            i0 = max(0, int(round(start_s * _TARGET_SR)))
            i1 = min(len(wav_16k), int(round(end_s * _TARGET_SR)))
            seg = wav_16k[i0:i1]
            if len(seg) < min_samples:
                seg = np.pad(seg, (0, min_samples - len(seg)), mode="constant")
            inputs = self._feature_extractor(
                seg,
                sampling_rate=_TARGET_SR,
                return_tensors="pt",
                padding=True,
            )
            inputs = {k: v.to(self._device) for k, v in inputs.items()}
            with torch.inference_mode():
                out = self._encoder(**inputs)
                emb = out.embeddings[0].detach().to("cpu").numpy()
            vecs.append(np.asarray(emb, dtype=np.float32))
        return np.stack(vecs, axis=0)

    def diarize(
        self,
        audio: Any,
        sample_rate: int,
        options: DiarizationOptions | None = None,
    ) -> DiarizationResult:
        opts = options or DiarizationOptions()
        t0 = time.perf_counter()

        wav_16k = _to_mono_16k(audio, int(sample_rate))
        if wav_16k.size == 0:
            raise ValueError("audio input is empty")
        duration_seconds = float(len(wav_16k)) / float(_TARGET_SR)

        wav_t = torch.from_numpy(wav_16k)
        raw_vad = silero_get_speech_timestamps(
            wav_t,
            self._vad,
            sampling_rate=_TARGET_SR,
            min_speech_duration_ms=int(round(opts.min_segment_seconds * 1000.0)),
            return_seconds=True,
        )
        vad_spans = [
            (float(item["start"]), float(item["end"]))
            for item in (raw_vad or ())
            if float(item["end"]) > float(item["start"])
        ]

        if not vad_spans:
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            return DiarizationResult(
                segments=[],
                speakers=[],
                duration_seconds=duration_seconds,
                model_id=self.model_id,
                elapsed_ms=elapsed_ms,
                metadata={"device": self._device, "vad_segments": 0},
            )

        windows = _window_speech_spans(vad_spans)
        embs = self._embed_windows(wav_16k, windows)
        labels = _cluster_embeddings(
            embs,
            num_speakers=opts.num_speakers,
            min_speakers=opts.min_speakers,
            max_speakers=opts.max_speakers,
        )
        segments, speakers = _merge_and_relabel(
            windows, labels, merge_gap_seconds=opts.merge_gap_seconds,
        )
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return DiarizationResult(
            segments=segments,
            speakers=speakers,
            duration_seconds=duration_seconds,
            model_id=self.model_id,
            elapsed_ms=elapsed_ms,
            metadata={
                "device": self._device,
                "vad_segments": len(vad_spans),
                "windows": len(windows),
            },
        )
