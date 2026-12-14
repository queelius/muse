# In-Distribution Affordances and the Two 400s

There is an old tension in API design between **mathematical uniformity** and **familiarity**. When your primary callers are pretrained LLMs rather than humans reading a reference manual, that tension sharpens into a concrete engineering rule:

> **Stay in-distribution at the boundary; be uniform underneath.**

Pretrained models have seen millions of examples of OpenAI's routes (`POST /v1/audio/speech`, `POST /v1/chat/completions`, `POST /v1/audio/transcriptions`, `POST /v1/embeddings`), standard REST status codes (`404`, `405` + `Allow`), and root discovery files (`/openapi.json`, `/health`, `/llms.txt`). Every time an endpoint matches pretraining priors, zero-shot accuracy rises and turn count drops. Every custom quirk costs an extra tool call — and for an agent, an extra round trip is far more expensive than a few extra lines of context.

## Bare-bones for humans, one source of truth

Humans still need a CLI (`muse status`, `muse telemetry report`, `muse telemetry traces`, `muse telemetry logs`). Historically, CLI subcommands and HTTP routes drift: someone renames a query parameter on the server, forgets a flag on the CLI, or adds a new endpoint that never gets a verb.

The compression fix was a single stdlib-only operation table (`src/muse/observability/spec.py`) from which the FastAPI routes and the Typer CLI (`src/muse/cli_impl/http_projection.py`) are both projected 1-to-1. Same verb names (`report`, `traces`, `series`, `profiles`, `logs`, `snapshot`), same parameter names (`model`, never `model_id`), same compact duration parser (`1h`, `24h`, `7d`, or raw seconds). One table, zero drift, and a parity test asserting that OpenAPI, the spec, and the CLI stay isomorphic.

Likewise, `/llms.txt` stopped being a static wall of text (or forcing a two-step hop to `/llms-full.txt`) and became **queryable**: `/llms.txt?modality=audio/speech`, `/llms.txt?model=qwen3-tts-0.6b-base`, `/llms.txt?q=voice`, `/llms.txt?loaded=true`. Narrow queries automatically inline full routes, request examples, saved voices, and measured timings in one fetch, because modern LLMs are far better at skimming 3 KB of decision-ready context once than making five sequential discovery calls.

## What two tiny 400s revealed

Later that afternoon, looking at `frodo`'s access logs from a real client session, two minor lines stood out:

```text
GET /v1/audio/speech/voices  400
GET /favicon.ico             400
```

Both looked harmless. Neither was.

### 1. Contradictory contracts trip agents immediately

On `/v1/audio/speech/voices`, the FastAPI signature declared `model: str | None = Query(None)` — so `/openapi.json` told LLMs that `model` was optional — and the prose summary in `/v1/capabilities` omitted `?model=` on three of the five saved-voice routes. Yet the gateway's light catalog unconditionally rejected `model=None` with `400 model_required`.

An LLM browsing saved voices naturally calls `GET /v1/audio/speech/voices` with no query string. Making `model` genuinely optional on saved-voice routes — defaulting cleanly when one `supports_saved_voices` model is enabled, aggregating across several, and disambiguating by voice name on `/{name}` — eliminated the contradiction and let the route answer from disk in milliseconds with zero GPU load.

### 2. The hidden cold-load-on-404 trap

Why did `GET /favicon.ico` return `400 model_required` instead of `404`? Because the gateway's catch-all proxy extracted `model` from *every* unmatched path before checking whether the path even existed.

Think about what an LLM does when it hallucinates a plausible URL — say `POST /v1/audio/align` instead of `POST /v1/audio/alignments` — and receives `400 model_required`:

1. It concludes the URL is valid and it merely forgot `model`.
2. It retries `POST /v1/audio/align` *with* `model: "qwen3-forced-aligner-0.6b"`.
3. The gateway never validated the route against the model's modality before calling `director.acquire()`. It **evicted warm models from the 12 GiB GPU and spent 20–60 seconds cold-loading a worker**, only for the worker to immediately answer `404 Not Found`.

The same thing happened if an agent sent a TTS model to `/v1/audio/transcriptions`.

### The fix: validate against the discovered route table before touching VRAM

Every Muse modality already declares its exact `(method, path)` routes in AST-discoverable metadata (`modality_discovery()`). Checking `(method, path)` and `manifest["modality"]` at the gateway *before* model extraction and *before* `director.acquire()` turned silent thrashing into instant, self-correcting errors:

- **Unknown path** → `404 not_found` with closest-route suggestions (`"Unknown route 'POST /v1/audio/align'. Did you mean /v1/audio/alignments?"`), 0 ms, zero cold loads.
- **Wrong HTTP method** → `405 method_not_allowed` with an `Allow` header, 0 ms, zero cold loads.
- **Wrong model modality** → `400 modality_mismatch` naming the model's real modality and routes (`"Model 'qwen3-tts-1.7b-voicedesign' has modality 'audio/speech' (use: POST /v1/audio/speech, ...), not 'audio/transcription'."`), 0 ms, zero evictions.
- **`GET /favicon.ico`** → `204 No Content`.

Small log anomalies are almost never just cosmetic. When your callers are agents, every misleading error message is a wasted loop — and on a single GPU, a wasted loop can cost a minute of cold-start latency.
