# Don't Throw Away the Signal

On a single 12 GiB GPU (an RTX 3060 on `frodo`), the difference between a warm model and a cold model is two orders of magnitude:

| Model | Modality | Hot latency | Cold load | Solo VRAM |
|---|---|---:|---:|---:|
| `qwen3-forced-aligner-0.6b` | `audio/alignment` | 88 ms | 19 s | 1.72 GiB |
| `qwen3-embedding-0.6b` | `embedding/text` | 115 ms | 13 s | 1.12 GiB |
| `whisper-base` | `audio/transcription` | 303–390 ms | 4 s | ~0.5 GiB |
| `qwen3.5-4b-q4` | `chat/completion` | 432 ms | 30 s | ~3.5 GiB |
| `qwen3-tts-0.6b-base` | `audio/speech` | 684–793 ms | 22–65 s | 2.4–2.9 GiB |
| `qwen3-tts-1.7b-voicedesign` | `audio/speech` | 0.6–2.2 s | 21–44 s | 4.2–4.7 GiB |
| `qwen3-asr-1.7b` | `audio/transcription` | 2.09 s | 55+ s | 3.91 GiB |
| `stable-audio-open-1.0` | `audio/generation` | 17.3–17.7 s | 20–39 s | 8.65 GiB |

Look at what that table lets an agent decide in one glance:

- All five of `qwen3-tts-0.6b-base`, `qwen3-forced-aligner-0.6b`, `qwen3-embedding-0.6b`, `qwen3.5-4b-q4`, and `whisper-base` **co-reside simultaneously on 12 GiB** with 2.21 GiB still free.
- `stable-audio-open-1.0` (8.65 GiB) can co-reside with `whisper-base` (~9.03 GiB combined), **not** with `qwen3-tts-1.7b-voicedesign` (4.7 GiB) — loading SFX will evict TTS.
- If an agent only needs consistent character voices from the saved-voice catalog, `qwen3-tts-0.6b-base` (0.7s hot, ~2.4 GiB) leaves room for everything else; `qwen3-tts-1.7b-voicedesign` is for designing new voices from text descriptions.

## Why rolling telemetry isn't enough

Muse already recorded request traces into a 7-day rolling SQLite database (`telemetry.db`). That's great for debugging what happened this afternoon, and bad as a memory of how fast or big a model actually is:

1. **Retention erases rare models.** If you haven't run `qwen3-asr-1.7b` in eight days, its measured cold load and hot latency vanish right when an agent needs to budget a call.
2. **Device-wide VRAM lies under co-residency.** Our first pass at syncing live telemetry into per-model profiles recorded `8.93 GiB` for `qwen3-tts-1.7b-voicedesign` — because `pynvml` measures total GPU memory across all resident workers, and another model happened to be loaded beside it. That's also how `qwen3-forced-aligner-0.6b` had ended up with a stale `9.98 GiB` stamp until a solo probe corrected it to `1.72 GiB`.

## Durable, unpolluted model profiles

The fix was a small, atomic JSON store (`~/.muse/model-profiles.json`, `src/muse/observability/profiles.py`) keyed by `(model_id, pool)` that survives `telemetry.db` pruning and updates incrementally from probes, boot sync, and live requests:

```json
{
  "qwen3-tts-0.6b-base": {
    "cuda": {
      "cold_load_ms": 62837.2,
      "cold_total_ms": 65452.5,
      "hot_latency_ms": 810.5,
      "hot_p50_ms": 734.2,
      "hot_p95_ms": 1312.3,
      "actual_vram_gb": 2.88,
      "peak_vram_gb": 2.88,
      "weights_gb": 1.71,
      "samples": 7,
      "source": "live"
    }
  }
}
```

One strict invariant keeps the numbers trustworthy: **latency updates on every successful request, but `actual_vram_gb` and `peak_vram_gb` only update from probes or `solo_gpu=True` live runs.** Co-resident neighbors never pollute a model's memory footprint.

Surfacing these profiles directly in `GET /v1/telemetry/profiles`, `GET /status`, `GET /v1/capabilities`, and inline hints in `/llms.txt` turns empirical measurements into first-class planning input — every probe and every run makes the next agent session smarter without repeating the experiment.
