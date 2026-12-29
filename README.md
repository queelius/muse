# Muse

[![tests](https://github.com/queelius/muse/actions/workflows/tests.yml/badge.svg)](https://github.com/queelius/muse/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/museq)](https://pypi.org/project/museq/)
[![PyPI Downloads](https://img.shields.io/pypi/dm/museq)](https://pypi.org/project/museq/)
![fresh-venv-smoke](https://github.com/queelius/muse/actions/workflows/fresh-venv-smoke.yml/badge.svg)

Muse serves speech, images, video, text, 3D and other modalities through one
HTTP gateway. It starts workers on demand, so one machine can offer a larger
catalog than fits in RAM or VRAM. OpenAI-compatible routes share the gateway
with specialized endpoints for tasks such as alignment, PDF parsing, stem
separation and sprite sheets.

**Already have a server?** Start with `GET /llms.txt` for a short guide or
`GET /v1/capabilities` for JSON. Both show which models are ready now.
See the [endpoint index](#http-endpoints) for the bundled routes and
[agent discovery](docs/AGENT_DISCOVERY.md) for examples and model provenance.

## Add a model or modality

- **Use an existing backend.** With `muse serve` running, pick a curated ID
  with `muse models list`, then run `muse pull qwen3.5-4b-q4`, for example. To search the Hub, try
  `muse search qwen3 --modality chat/completion --max-size-gb 10`.
  [Resolvers](docs/RESOLVERS.md) also accept Hugging Face URIs and local GGUF files.
- **Bring your own model.** Add a trusted [model script](docs/MODEL_SCRIPTS.md)
  under `~/.muse/models/`.
- **Add a new task.** Put a [modality package](docs/MODALITIES.md) in
  `src/muse/modalities/` or `$MUSE_MODALITIES_DIR`. An optional
  [Hugging Face plugin](docs/HF_PLUGINS.md) adds search and pull support.

Use the CLI for installation, serving, configuration, diagnostics and the MCP
bridge. Every management command is a client of a running `muse serve`.
Send inference requests over HTTP or use the generated MCP tools.

## Install

Use Python 3.10 or newer. Install the gateway and CLI from PyPI (published
under `museq`; the CLI command and Python import remain `muse`):

```bash
python -m pip install "museq[server]"
```

Or install in editable mode from a local git checkout:

```bash
python -m pip install -e ".[server]"
```

`muse pull` creates a separate environment for each model and installs
its dependencies there. The gateway can serve the catalog and publish
all route schemas without its own copy of PyTorch or Diffusers.
See [storage](docs/STORAGE.md) for how Muse shares identical files.

Choose additional extras when you need them in your current environment.

- `mcp` runs the client bridge with local media previews.
- `audio`, `audio-kokoro`, `images` and `embeddings` support direct backend
  development and tests. Kokoro also needs the system package `espeak-ng`.
- `dev` adds pytest and coverage tools.

## Quick start

Install the system dependency `espeak-ng` for Kokoro. Muse is
closed-by-default (`127.0.0.1`, `auth.anonymous_scope: none`), so start a
local server with a bearer token (`MUSE_TOKEN`), then pull the model
through it from a second terminal. The CLI reads `MUSE_TOKEN`, and
`MUSE_SERVER` when the server is not at `http://127.0.0.1:6873`.

```bash
export MUSE_TOKEN="$(openssl rand -hex 32)"
muse serve --host 127.0.0.1 --port 6873
```

For quick local-only development without tokens, `muse serve --dev` disables
authentication for that process (`auth.anonymous_scope=*`, without modifying
`config.yaml`); do not use `--dev` on untrusted networks.

```bash
export MUSE_TOKEN=...  # the same value
muse pull kokoro-82m
```

`muse pull` runs as a job on the server and prints its log as it goes.
Without a running server, it says which URL it tried and exits 1.

From this checkout, `make start-dev` runs Muse on loopback with debug
logs in your terminal. Press Ctrl+C to stop. If a service already uses
port 6873, try `make start-dev PORT=6874` and `make health PORT=6874`.
Run `make` to list shortcuts.

In a second terminal, check the gateway with `make health` and `make llms`
or use curl. Discovery does not start a worker. The first inference
request loads the selected model.

```bash
curl -fsS -H "Authorization: Bearer $MUSE_TOKEN" http://127.0.0.1:6873/llms.txt
curl -fsS -H "Authorization: Bearer $MUSE_TOKEN" 'http://127.0.0.1:6873/v1/capabilities?modality=audio/speech'
curl -fsS http://127.0.0.1:6873/v1/audio/speech \
  -H "Authorization: Bearer $MUSE_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"input":"Hello world","model":"kokoro-82m","voice":"af_heart"}' \
  --output hello.wav
```

### More requests

Pull the model named in each example first. Use `muse models list` to check
the catalog. Send `-H "Authorization: Bearer $MUSE_TOKEN"` (or a scoped
token from `muse auth mint`) with proxied requests.

```bash
# Embeddings (accepts single string or list)
curl -fsS -X POST http://localhost:6873/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"input":"hello world","model":"all-minilm-l6-v2"}'

# Image embeddings (input is data: URL or http(s):// URL; mirrors /v1/embeddings)
IMG_B64=$(base64 -w0 cat.png)
curl -fsS -X POST http://localhost:6873/v1/images/embeddings \
  -H "Content-Type: application/json" \
  -d "{\"input\":\"data:image/png;base64,${IMG_B64}\",\"model\":\"dinov2-small\"}"

# Audio embeddings (multipart upload; one or more `file` parts; mirrors /v1/embeddings envelope)
# The bundled MERT default is CC-BY-NC-4.0 and restricted to non-commercial use.
curl -fsS -X POST http://localhost:6873/v1/audio/embeddings \
  -F "file=@clip.wav" \
  -F "model=mert-v1-95m"

# Speech/audio quality assessment (named, scaled axes)
# Long clips are scored in bounded 10-second windows; metadata includes
# every segment, the literal worst segment, and a `worst_review_segment`
# that ignores subsecond tail windows when a longer candidate exists.
# The decoded-duration cap defaults to 600 seconds
# (MUSE_AUDIO_QUALITY_MAX_DURATION_SECONDS).
muse pull utmos
curl -fsS -X POST http://localhost:6873/v1/audio/quality \
  -F "file=@narration.wav" \
  -F "model=utmos"

# Forced alignment: timestamp a trusted transcript without running ASR.
# `language` accepts a supported name or common code and may be omitted.
muse pull qwen3-forced-aligner-0.6b
curl -fsS -X POST http://localhost:6873/v1/audio/alignments \
  -F "file=@narration.wav" \
  -F "text=Once upon a time, there was a curious fox." \
  -F "language=en" \
  -F "model=qwen3-forced-aligner-0.6b"

# Chat (OpenAI-compatible incl. tools and streaming)
curl -fsS -X POST http://localhost:6873/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3.5-4b-q4","messages":[{"role":"user","content":"Capital of France?"}]}'

# Rerank documents with a Cohere-compatible request
curl -fsS -X POST http://localhost:6873/v1/rerank \
  -H "Content-Type: application/json" \
  -d '{
    "query": "what is muse?",
    "documents": [
      "muse is an audio server",
      "muse is a multi-modality generation server",
      "muse is the goddess of inspiration"
    ],
    "model": "bge-reranker-v2-m3",
    "top_n": 2,
    "return_documents": true
  }'

# Summarize text with a Cohere-compatible request
curl -fsS -X POST http://localhost:6873/v1/summarize \
  -H "Content-Type: application/json" \
  -d '{
    "text": "muse is a model-agnostic multi-modality generation server. It hosts text, image, audio, and video models behind a unified HTTP API that mirrors OpenAI where possible.",
    "length": "short",
    "format": "paragraph",
    "model": "bart-large-cnn"
  }'

# Music generation (capability-gated; default model: stable-audio-open-1.0)
curl -fsS -X POST http://localhost:6873/v1/audio/music \
  -H "Content-Type: application/json" \
  -d '{"prompt":"ambient piano with light rain","model":"stable-audio-open-1.0","duration":10.0}' \
  --output music.wav

# Sound effects generation (same model, different intent)
curl -fsS -X POST http://localhost:6873/v1/audio/sfx \
  -H "Content-Type: application/json" \
  -d '{"prompt":"footsteps on gravel","model":"stable-audio-open-1.0","duration":3.0}' \
  --output footsteps.wav

# Full song with lyrics (ACE-Step; GPU-required, 48kHz stereo).
# Omit "lyrics" (or leave it empty) for an instrumental backing track.
curl -fsS -X POST http://localhost:6873/v1/audio/music \
  -H "Content-Type: application/json" \
  -d '{"prompt":"dreamy synthpop, female vocal","model":"ace-step-v1-3.5b","duration":120.0,"lyrics":"[verse]\nneon rain on empty streets\n[chorus]\nwe are electric"}' \
  --output song.wav

# Image inpainting (multipart: image + mask + prompt)
# White mask pixels are regenerated; black pixels are kept.
curl -fsS -X POST http://localhost:6873/v1/images/edits \
  -F "image=@scene.png" \
  -F "mask=@mask.png" \
  -F "prompt=add a moon to the sky" \
  -F "model=sd-turbo" \
  -F "size=512x512" \
  -F "n=1"

# Reference-image edit (multipart: 1-4 image[] parts, no mask; FLUX.2 klein).
# Same request shape as OpenAI gpt-image edits; size/quality/output_format work too.
curl -fsS -X POST http://localhost:6873/v1/images/edits \
  -F "image[]=@character-front.png" \
  -F "image[]=@character-side.png" \
  -F "prompt=the same character, now reading in a library" \
  -F "model=flux2-klein-4b" \
  -F "size=1536x1024" \
  -F "quality=medium"

# Image variations (multipart: image only, no prompt)
curl -fsS -X POST http://localhost:6873/v1/images/variations \
  -F "image=@scene.png" \
  -F "model=sd-turbo" \
  -F "size=512x512" \
  -F "n=2"

# Image upscale (multipart: 4x super-resolution; SD x4 supports scale=4 only)
curl -fsS -X POST http://localhost:6873/v1/images/upscale \
  -F "image=@source.png" \
  -F "model=stable-diffusion-x4-upscaler" \
  -F "scale=4" \
  -F "prompt=high detail" \
  | jq -er '.data[0].b64_json' \
  | base64 -d > upscaled.png

# Raster-to-SVG vectorization. Raw SVG output is convenient for Manim;
# use response_format=json to also receive dimensions, seed, and usage.
muse pull starvector-1b-im2svg
curl -fsS -X POST http://localhost:6873/v1/images/vectorize \
  -F "image=@diagram.png" \
  -F "model=starvector-1b-im2svg" \
  -F "response_format=svg" \
  --output diagram.svg

# Image segmentation (multipart: SAM-2 promptable masks)
# Mode 1: automatic (sweep grid of point prompts internally)
curl -fsS -X POST http://localhost:6873/v1/images/segment \
  -F "image=@scene.png" \
  -F "model=sam2-hiera-tiny" \
  -F "mode=auto" \
  -F "max_masks=8"

# Mode 2: foreground click points
curl -fsS -X POST http://localhost:6873/v1/images/segment \
  -F "image=@scene.png" \
  -F "model=sam2-hiera-tiny" \
  -F "mode=points" \
  -F 'points=[[150, 200]]'

# Mode 3: bounding boxes
curl -fsS -X POST http://localhost:6873/v1/images/segment \
  -F "image=@scene.png" \
  -F "model=sam2-hiera-tiny" \
  -F "mode=boxes" \
  -F 'boxes=[[50, 60, 250, 240]]' \
  -F "mask_format=rle"

# Video generation. This example decodes the default MP4 response.
curl -fsS -X POST http://localhost:6873/v1/video/generations \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "a flag waving in the wind",
    "model": "wan2-1-t2v-1-3b",
    "duration_seconds": 5.0,
    "fps": 5,
    "size": "832x480",
    "steps": 30
  }' \
  | jq -er '.data[0].b64_json' \
  | base64 -d > flag.mp4
```

### LoRA adapters

Pull a LoRA like any other model, for example `muse pull
hf://nerijs/pixel-art-xl` or the curated `pixel-art-xl`. Pass `--base
<muse-id-or-hf-repo>` to choose the base model. Set `lora_scale` per request
in the JSON body, or in `extra_body` with the OpenAI SDK. For pixel-art sprites
on FLUX.2 klein, pull `flux2-klein-4b` first, then `klein-pixel-art`. Then POST
the result to `/v1/images/pixelize` (see `docs/PIXELART.md`).

From Python, call these routes with any HTTP library. The OpenAI-shaped routes
also work with the OpenAI SDK, as shown below.

### Narration speech

Kokoro supports `timestamps: true` on `/v1/audio/speech`: the response becomes
JSON containing the encoded audio, its SHA-256, and one timing per written
whitespace-separated word. `measured: false` marks words without native timing;
`timing.estimated_words` makes that visible. Native timings come from Kokoro's English pipeline
(its `lang_code` is always `a` in muse today), so a non-English voice gets timings
from English G2P and is not a reliable measurement; streaming timestamps and models
without native timings return 400.
Send `pronunciations` separately from display `input`, using whole-word `term`
or character `spans` targets with `respell` or supported `ipa` replacements.

```bash
curl -fsS http://localhost:6873/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kokoro-82m","voice":"af_heart","input":"Superposition adds waves.","timestamps":true,"pronunciations":[{"term":"superposition","ipa":"ˌsupɚpəzˈɪʃən"}]}'
```

Speech responses carry voice, speed, audio fingerprint (except streaming), and
pronunciation digest headers alongside model provenance. Timings belong to that
exact take; preserve them with its audio through client-side joins/conversions.

Pull `qwen3-asr-1.7b` for transcript-only listening on
`/v1/audio/transcriptions`. It refuses word timestamps, segment formats
(`verbose_json`, `srt`, `vtt`), and translation; use `/v1/audio/alignments` for
reference-word times. Omit `prompt` during pronunciation checks so the listener
is not biased toward the expected words. The standalone
`scripts/bench/speech_compare.py` checks real beats or a pronunciation lexicon
with `af_heart` and `am_puck`; see the
[narration acceptance results](docs/benchmarks/2026-10-24-narration-acceptance.md).

### Audio alignment

`audio/alignment` uses the curated Qwen3 ForcedAligner 0.6B model to locate
words from a known transcript; it does not transcribe or rewrite the text.
The multipart fields are `file` and `text` (required), plus `model` and
`language` (optional). English, Chinese, Cantonese, French, German, Italian,
Japanese, Korean, Portuguese, Russian, and Spanish are supported. Common
codes such as `en`, `zh`, and `es` are accepted.

The response includes `duration_seconds` and ordered `words` with `word`,
`start`, `end`, and `confidence`. Confidence is the mean probability of the
word's start/end timestamp tokens; it is useful for ranking suspicious spans
but is not a calibrated speech-quality or pronunciation score. Uploads default
to 50 MB, five decoded minutes, and 50,000 transcript characters; the Qwen
runtime additionally rejects more than 2,048 alignable words or 8,192 prepared
input tokens before inference. Configure the corresponding
`MUSE_AUDIO_ALIGNMENT_MAX_*` variables to lower the request-level caps.

### Chat and vision with the OpenAI SDK

Install the `openai` Python package and point the client at Muse's `/v1`.
Set `MUSE_TOKEN` (or a scoped bearer token) in the client environment.
These examples use `muse pull qwen3.5-4b-q4` and `muse pull smolvlm-instruct`.

```python
import base64
import os
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:6873/v1",
    api_key=os.environ["MUSE_TOKEN"],
)
answer = client.chat.completions.create(
    model="qwen3.5-4b-q4",
    messages=[{"role": "user", "content": "What is the capital of France?"}],
)
print(answer.choices[0].message.content)

with open("photo.png", "rb") as f:
    data_url = "data:image/png;base64," + base64.b64encode(f.read()).decode()

r = client.chat.completions.create(
    model="smolvlm-instruct",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "What's in this image?"},
            {"type": "image_url", "image_url": {"url": data_url}},
        ],
    }],
)
print(r.choices[0].message.content)
```

## How Muse shares memory

`muse serve` auto-restarts crashed worker processes with exponential backoff.
Individual model failures don't take down the server or other modalities.

Muse **loads models on demand**. You can enable more models than fit on
one machine. The first request starts a worker and loads the weights.
Subsequent requests reuse the model while it stays resident.

Under memory pressure, Muse unloads the least recently used idle model
first. If an occasional large job displaces several small models you
often reuse, try `MUSE_EVICTION_POLICY=fewest`. This may cost more when
you alternate between large models. See the
[workload comparison](docs/benchmarks/2026-12-12-residency.md).

`muse models warmup kokoro-82m` loads a model ahead of traffic. The
default idle timeout is ten minutes. Inference resets the timer when the
request ends. Warmup of a resident model leaves it unchanged. A load
that needs space can evict idle models earlier.

`GET /status` shows each resident's remaining idle time, active requests,
queue depth and pool, plus the space available for another load. The
[agent benchmark](docs/benchmarks/2026-12-12-agent-residency.md)
compares clients making the same requests with different information.
For multi-agent workloads, Muse pairs broadcast capacity queueing on
sync routes with an async `POST /v1/batches` DAG runner; see
[AI-first API design and request scheduling](docs/SCHEDULING.md).

`muse models list` shows a five-state status indicator: `enabled_loaded`
(filled circle) for resident workers, `enabled_unloaded` (half circle)
for catalog-enabled-but-unloaded, plus the existing `disabled`,
`recommended`, and `available` states. `/v1/models` gains `loaded`,
`last_loaded_at`, and `unservable_reason` per entry. Headroom margins
are tunable via `MUSE_GPU_HEADROOM_GB` (default 1.0) and
`MUSE_CPU_HEADROOM_GB` (default 2.0). Optional `MUSE_GPU_BUDGET_GB` and
`MUSE_CPU_BUDGET_GB` values cap Muse's total resident working set;
physical capacity remains the hard ceiling, while current free memory
governs each load's admission and any same-pool eviction.

Enabled means eligible for lazy loading, not that a model has passed a
live inference check. `/v1/models` keeps enabled models visible and reports
an actionable `unservable_reason` for stale artifact provenance, missing
model directories/interpreters, missing sizing data, or permanent capacity limits.
These prerequisites are rechecked on listing and cold requests, so repairing
or re-pulling a model updates its status without restarting Muse. Blocked
cold requests fail before admission or eviction; Muse never silently
downloads replacements or bypasses provenance checks. `/health` remains
gateway health, not a guarantee that every catalogued model can load.
Admin model status exposes the same `unservable_reason`; `loaded` requires
a ready, verified-live worker, while retained worker fields remain available
for diagnosis. A null reason is not a dependency or inference smoke test.

## CLI

Three commands run locally: `muse serve`, `muse mcp` and `muse auth`
(token tooling). Every other command is generated from the admin API table
and sends one request to a running server. The [admin endpoints](#admin-endpoints)
table pairs each command with its route.

Each generated command shares the same options. `--server` and `--token`
override `MUSE_SERVER` and `MUSE_TOKEN`. `--json` prints the response
body unchanged. `--timeout` bounds the wait; for a job, the wait for it to
finish. Output is a table on a terminal and plain text when piped. Exit
codes: 0 success, 1 server error or unreachable server, 2 refused request or
bad arguments, 3 job still running at `--timeout`. A failed job exits with
its own return code. The telemetry read views also accept `--offline` to
read the local SQLite store.

| Command | Description |
|---|---|
| `muse serve [--dev]` | start the HTTP gateway and load models on demand (`--dev` disables auth for that process) |
| `muse pull <model-id-or-uri>` | download weights, install deps and run the probe (accepts a bundled id or a resolver URI like `hf://org/repo@variant` or `github://owner/repo/pkg`; a failed probe exits 1 and leaves the model disabled; `--no-probe` opts out; `--id` names the catalog entry for a URI; `--revision <commit, tag or branch>` installs the commit it resolves to for `hf://` and `github://`; `--modality <tag>` picks the modality when the repo's Hub metadata does not decide it, since muse never guesses from repo names) |
| `muse search <query> [--modality M]` | search Hugging Face via the available modality plugins |
| `muse models list [--modality X]` | list known and pulled models with five-state status (enabled_loaded / enabled_unloaded / disabled / recommended / available) |
| `muse models info <model-id>` | show the catalog entry, memory and live state |
| `muse models remove <model-id> [--purge]` | unregister; optionally delete its unshared Muse-owned venv and weights |
| `muse models enable <model-id>` | enable a pulled model and load it |
| `muse models disable <model-id>` | disable a model and unload it |
| `muse models warmup <model-id>` | load a model ahead of traffic without reserving it against eviction |
| `muse models release-idle` | unload every model with no request in flight; lists what it released and skipped |
| `muse models probe [<id>]` | measure resource use with a test inference (every enabled model without an id) |
| `muse models set-device <id> <device>` | override device placement for one model |
| `muse models set-gpu-layers <id> <n>` | set the GGUF layer split, with `--all` and `--clear` alternatives |
| `muse models refresh <id> \| --all \| --enabled` | re-install exactly what `muse pull` installs (museq[server] plus the model's pip_extras) into per-model venv(s) (after `pip install -U museq`) |
| `muse config generate \| show \| path \| get \| set \| unset` | manage the server's `config.yaml` (see Configuration below) |
| `muse doctor resources [--repair]` | inspect Muse's owned-resource registry; optionally clean verified stale or orphan records |
| `muse doctor storage` | report Muse-owned storage, shared caches, broken references, and reclaimable space without changing files |
| `muse storage prune [--dry-run] [--include-unreferenced]` | reclaim old partial and staging data; optionally include unregistered retained model files |
| `muse storage dedupe [--dry-run]` | find or hardlink duplicate packages and weight blobs |
| `muse telemetry db \| export \| prune` | show, export and prune the telemetry database |
| `muse status`, `muse telemetry report \| traces \| series \| profiles \| logs \| snapshot` | live status and telemetry views |
| `muse workers restart <port>` | restart or revive a worker |
| `muse jobs list \| get <id>` | inspect admin jobs |
| `muse mcp [--http]` | run an MCP server bridging muse to LLM clients |

Use `muse --help` or `muse models --help` for the full command list.
Send inference requests via HTTP or MCP.

`muse doctor resources` is read-only by default and does not scan unrelated
host processes. After a crash or forced shutdown, start `muse serve` again and
run it with `--repair` to remove stale records and terminate only orphan Muse
process leaders whose recorded identity
can still be verified; unverifiable or changed identities are refused and
reported for manual investigation. Normal `Ctrl+C` shutdown should release the
same resources without needing repair.

`muse doctor storage` separates the Muse-owned catalog directory from the
user-wide Hugging Face and pip caches. `muse storage prune` only deletes old
partial downloads and abandoned staging workspaces by default. Unregistered
venvs and weights may have been deliberately retained by `muse models remove`,
so deleting them requires `--include-unreferenced`; shared caches are always
report-only. Pulls automatically run this narrow safe cleanup when disk
headroom falls below the configured limits. See
[Storage lifecycle](docs/STORAGE.md) for ownership and safety details.

## Running as a user service

On Linux with systemd, choose the address and port, install once, then start.

```bash
make config HOST=127.0.0.1 PORT=6873
make service-install
make start
make status
```

`make config` shows the config path and binding. Use `make restart` after
changes, `make logs` to follow the journal and `make stop` to stop until
the next start or login. `make service-remove` stops and disables the
service and removes its unit. It keeps your models and configuration.
See [service settings](docs/CONFIG.md#running-muse-with-systemd) for
network access and upgrades.

## Configuration

Every muse server setting lives in one registry and resolves by precedence
**CLI flag > `MUSE_*` env var > `~/.muse/config.yaml` > built-in default**. The bootstrap paths `MUSE_CONFIG` and `MUSE_CATALOG_DIR` are resolved
before reading the file.

```bash
muse config generate            # write a commented ~/.muse/config.yaml
muse config show                # effective value + source for every setting
muse config set server.idle_timeout_seconds 0   # e.g. disable idle eviction
```

The config file holds SERVER / global settings (memory budgets, request-size
limits, idle-timeout, paths, fetch policy). Per-model state (enable/disable,
device pin, memory measurements) lives in `~/.muse/catalog.json` and is managed
with `muse models ...`. See [docs/CONFIG.md](docs/CONFIG.md) for the full
settings inventory and precedence rules.

## HTTP endpoints

### Discovery

| Endpoint | Purpose |
|---|---|
| `GET /` | Live JSON overview by default. Request Markdown with `Accept: text/markdown`. Browsers go to the dashboard when enabled. |
| `GET /.well-known/muse.json` | Small JSON map of discovery URLs and caller auth modes. |
| `GET /llms.txt` | Queryable Markdown agent guide (`?modality=`, `?model=`, `?q=`, `?loaded=true`, `?full=true`). Narrow queries expand full examples inline. |
| `GET /v1/capabilities` | JSON route declarations, server limits, model options, readiness and revisions (`?modality=`, `?model=`, `?q=`, `?loaded=true`). |
| `GET /openapi.json` | Gateway and modality schemas, examples and response formats. |
| `GET /docs`, `GET /redoc` | Interactive Swagger UI and the ReDoc reference. |
| `GET /v1/models` | OpenAI-style list of enabled and resident models. |
| `GET /health` | Gateway and worker health, plus model and modality IDs. |

`/llms.txt` and `/v1/capabilities` accept `?modality=audio/speech` or
`?model=kokoro-82m`. Unknown and mismatched filters return 404. Discovery
does not load models. Only `/health` and the static `/dashboard` shell are
unauthenticated by default (`auth.anonymous_scope: none`); set `MUSE_TOKEN`
or mint scoped tokens via `muse auth mint` (see [docs/AUTH.md](docs/AUTH.md)).
In Swagger, [paste your bearer token into MuseBearer](docs/AGENT_DISCOVERY.md#try-a-protected-request-in-swagger).

A route in OpenAPI describes what Muse implements. Check `/v1/capabilities`
for enabled models and match each route's `requires_any` against the model's
capabilities. A model may support only some operations in its modality.
For live capacity and recent requests, see [diagnostics](#live-status-and-diagnostics).

### Inference and voice management

These routes ship with Muse. Check the live capabilities for available models,
optional `model` fields and supported inputs. See [chat](docs/CHAT_COMPLETION.md),
[decisions](docs/DECISIONS.md) and [pixel art](docs/PIXELART.md) for worked examples.

| Modality | Routes | Purpose |
|---|---|---|
| `3d/generation` | `POST /v1/3d/generations`<br>`POST /v1/3d/from-image` | Generate a GLB mesh from text or an image. |
| `audio/alignment` | `POST /v1/audio/alignments` | Align a known transcript to audio. |
| `audio/classification` | `POST /v1/audio/classifications` | Classify sounds, emotions or languages. |
| `audio/diarization` | `POST /v1/audio/diarize` | Identify speaker turns and time ranges. |
| `audio/embedding` | `POST /v1/audio/embeddings` | Embed one or more recordings. |
| `audio/generation` | `POST /v1/audio/music`<br>`POST /v1/audio/sfx` | Generate music or sound effects. |
| `audio/process` | `POST /v1/audio/process` | Trim, normalize or otherwise process a recording. |
| `audio/quality` | `POST /v1/audio/quality` | Score speech naturalness or production quality. |
| `audio/separation` | `POST /v1/audio/separate` | Separate vocals and instrumental stems. |
| `audio/speech` | `POST /v1/audio/speech`<br>`GET /v1/audio/speech/voices`<br>`GET /v1/audio/speech/voices/{name}`<br>`GET /v1/audio/speech/voices/{name}/audio`<br>`PATCH /v1/audio/speech/voices/{name}`<br>`POST /v1/audio/speech/voices`<br>`DELETE /v1/audio/speech/voices/{name}` | Synthesize speech, browse voices or manage saved references. |
| `audio/transcription` | `POST /v1/audio/transcriptions`<br>`POST /v1/audio/translations` | Transcribe audio or translate speech into English. |
| `chat/completion` | `POST /v1/chat/completions`<br>`POST /v1/completions`<br>`POST /completion` | Chat or complete a raw prompt. The bare alias accepts llama-server requests. |
| `decision/evaluation` | `POST /v1/systemone`<br>`POST /v1/systemone/batch` | Answer Choice, Score and Noul questions for one state or a batch. |
| `document/parse` | `POST /v1/documents/parse` | Extract text or Markdown from a PDF. |
| `embedding/text` | `POST /v1/embeddings` | Embed a string or a batch of strings. |
| `image/animation` | `POST /v1/images/animations` | Animate an image or generate frames from a prompt. |
| `image/cv` | `POST /v1/images/depth`<br>`POST /v1/images/keypoints`<br>`POST /v1/images/detect` | Estimate depth, locate keypoints or detect objects. |
| `image/embedding` | `POST /v1/images/embeddings` | Embed images supplied as data or HTTP URLs. |
| `image/generation` | `POST /v1/images/generations`<br>`POST /v1/images/edits`<br>`POST /v1/images/variations` | Generate, edit or vary an image. |
| `image/inpaint` | `POST /v1/images/inpaint` | Fill a masked area without a text prompt. |
| `image/matting` | `POST /v1/images/matting` | Extract a foreground with an alpha channel. |
| `image/ocr` | `POST /v1/images/ocr` | Read text from an image. |
| `image/pixelart` | `POST /v1/images/pixelize`<br>`POST /v1/images/autotile`<br>`POST /v1/images/spritesheet` | Quantize pixel art, build autotiles or bake a sprite sheet. |
| `image/segmentation` | `POST /v1/images/segment` | Produce automatic or prompted masks. |
| `image/upscale` | `POST /v1/images/upscale` | Increase image resolution. |
| `image/vectorization` | `POST /v1/images/vectorize` | Convert raster artwork to SVG. |
| `text/classification` | `POST /v1/moderations`<br>`POST /v1/text/classifications` | Moderate content or classify text. |
| `text/extract` | `POST /v1/text/extract`<br>`POST /v1/text/redact` | Find named entities or redact sensitive text. |
| `text/rerank` | `POST /v1/rerank` | Rank documents against a query. |
| `text/summarization` | `POST /v1/summarize` | Condense a passage. |
| `text/translation` | `POST /v1/translate`<br>`POST /translate`<br>`GET /languages` | Translate text or list supported language pairs. |
| `video/generation` | `POST /v1/video/generations` | Generate a video clip. |

Most request errors use `{"error":{"code":"...","message":"...","type":"..."}}`.
Check the HTTP status before saving media. Some compatibility routes, including
translation, return a `detail` field for malformed input.

### Admin endpoints

Configure `MUSE_TOKEN` (or a token covering `admin` in `auth.db` /
`tokens.yaml`) and send `Authorization: Bearer <token>`. See
[docs/AUTH.md](docs/AUTH.md) and
[access settings](docs/CONFIG.md#access-to-the-gateway).

Every admin route has one generated CLI command. Both come from one table,
`muse.admin.spec.ADMIN_OPS`. A job route returns 202 with a `job_id`. The CLI
follows the job's log and exits with its status.

| Endpoint | CLI | Purpose |
|---|---|---|
| `GET /v1/admin/models` | `muse models list` | List bundled, recommended and pulled models with status and memory |
| `GET /v1/admin/models/{model_id}` | `muse models info` | Show one model's catalog entry, manifest, memory and live state |
| `DELETE /v1/admin/models/{model_id}` | `muse models remove` | Unregister a model from the catalog |
| `POST /v1/admin/models/{model_id}/enable` | `muse models enable` | Enable a pulled model and load it into a worker, as a job |
| `POST /v1/admin/models/{model_id}/disable` | `muse models disable` | Disable a model and unload it from its worker |
| `POST /v1/admin/models/{model_id}/warmup` | `muse models warmup` | Load a model now without serving a request |
| `POST /v1/admin/models/{model_id}/device` | `muse models set-device` | Pin a model's load device, overriding its manifest and the --device flag |
| `POST /v1/admin/models/{model_id}/gpu-layers` | `muse models set-gpu-layers` | Pin a GGUF model's llama.cpp GPU layer count |
| `POST /v1/admin/models/probe` | `muse models probe` | Measure VRAM/RAM by loading a model and running representative inference, as a job |
| `POST /v1/admin/models/refresh` | `muse models refresh` | Re-install museq[server] and the model's pip_extras into per-model venvs, as a job |
| `POST /v1/admin/models/release-idle` | `muse models release-idle` | Unload every model that has no request in flight, now |
| `POST /v1/admin/models/pull` | `muse pull` | Download weights and install dependencies for a model, as a job |
| `GET /v1/admin/search` | `muse search` | Search resolvers (Hugging Face or a local GGUF dir) for pullable models |
| `GET /v1/admin/weights` | `muse weights list` | Discover and inspect weight artifact sets across configured filesystem roots |
| `POST /v1/admin/weights/verify` | `muse weights verify` | Verify completeness and SHA-256 integrity of a weight file, directory or manifest |
| `POST /v1/admin/weights/manifest` | `muse weights manifest` | Hash a weight set and produce a portable SHA-256 + Git provenance manifest |
| `GET /v1/admin/config/path` | `muse config path` | Print the server's config.yaml path |
| `GET /v1/admin/config` | `muse config show` | Show every setting's value and source (env, file or default) |
| `POST /v1/admin/config/generate` | `muse config generate` | Write a fully commented config.yaml template to the config path |
| `GET /v1/admin/config/{key}` | `muse config get` | Print one setting's value |
| `PUT /v1/admin/config/{key}` | `muse config set` | Write one setting into config.yaml (strict validation) |
| `DELETE /v1/admin/config/{key}` | `muse config unset` | Remove one setting from config.yaml so it falls back to env or default |
| `GET /v1/admin/storage` | `muse doctor storage` | Inspect owned and adjacent shared storage without changing it |
| `POST /v1/admin/storage/prune` | `muse storage prune` | Delete old partial and staging data; unreferenced models need opt-in |
| `POST /v1/admin/storage/dedupe` | `muse storage dedupe` | Hardlink duplicate package files and weight blobs of at least 64 KiB |
| `POST /v1/admin/doctor/resources` | `muse doctor resources` | Inspect Muse's process registry; optionally repair verified orphans |
| `GET /v1/admin/telemetry/db` | `muse telemetry db` | Show the telemetry SQLite database location, bounds and event counts |
| `GET /v1/admin/telemetry/export` | `muse telemetry export` | Download raw telemetry events as JSON or CSV |
| `POST /v1/admin/telemetry/prune` | `muse telemetry prune` | Delete telemetry events older than a duration |
| `POST /v1/admin/workers/{port}/restart` | `muse workers restart` | Restart (or revive) the worker on a port |
| `GET /v1/admin/jobs` | `muse jobs list` | List recent admin jobs, newest first |
| `GET /v1/admin/jobs/{job_id}` | `muse jobs get` | Show one admin job and its log |

Use `warmup` for a cold model. It does not prevent eviction or reset the
idle timer of an already loaded model. This gateway has no `pin` or
`unpin` operation. Check `/status` for current residency.

Configure the bearer token before starting the server.

```bash
export MUSE_TOKEN="$(openssl rand -hex 32)"  # or any non-empty value
muse serve  # binds 127.0.0.1:6873 with admin, discovery, inference and telemetry active
```

Without a token covering `admin`, requests to `/v1/admin/*` return
`503 admin_disabled`. With a token configured, missing credentials return
`401 missing_token`, invalid credentials return `403 invalid_token`, and
tokens lacking the route return `403 insufficient_scope`.

```bash
TOKEN="$MUSE_TOKEN"
H="Authorization: Bearer $TOKEN"

# enable a pulled model (worker spawns or joins existing venv-group)
curl -fsS -X POST -H "$H" http://localhost:6873/v1/admin/models/kokoro-82m/enable

# Set JOB_ID to the job_id from the response before polling
curl -fsS -H "$H" "http://localhost:6873/v1/admin/jobs/$JOB_ID"

# disable a loaded model (sync)
curl -fsS -X POST -H "$H" http://localhost:6873/v1/admin/models/kokoro-82m/disable

# live status (models, workers, pools, recent events)
curl -fsS -H "$H" "http://localhost:6873/status?model=kokoro-82m"

# full node status
curl -fsS -H "$H" http://localhost:6873/status
```

Python (use the AdminClient):

```python
from muse.admin.client import AdminClient

# Reads MUSE_SERVER and MUSE_TOKEN from env when unset.
admin = AdminClient()

job = admin.enable("kokoro-82m")
final = admin.wait(job["job_id"])
print(final["state"], final.get("result"))

print(admin.status("kokoro-82m"))
print(admin.status())
```

The management CLI is a client of this API. It reads the server from
`MUSE_SERVER` and the bearer from `MUSE_TOKEN`. When no server answers,
it names the URL it tried and exits 1. It never edits the catalog itself.

Online enable warms the model through the same memory admission and eviction
policy used by inference requests. If a shared worker must restart, an active
sibling request makes the operation fail with `503 model_in_use`; retry after
that request finishes. An incompletely cleaned-up startup remains accounted
and blocked until an explicit disable successfully releases it.

### Scoped token auth and attenuation

Muse authorizes every endpoint through a single Boolean set algebra
(`principal -> S ⊆ U`) over its finite discovered endpoint universe, backed
by `MUSE_TOKEN`, an isolated `0600` SQLite WAL store (`~/.muse/auth.db`),
and optional `~/.muse/tokens.yaml`. See [docs/AUTH.md](docs/AUTH.md) for
the grammar (`|`, `&`, `-`, `~`) and `muse auth` commands
(`explain`, `check`, `mint`, `list`, `revoke`, `accounts`, `disable-account`,
`policy`).

| Endpoint | Purpose |
|---|---|
| `GET /v1/auth/whoami` | Inspect the caller's principal, scope expression, and exact allowed endpoints. |
| `POST /v1/auth/derive` | Mint a short-lived attenuated child token (`S_child = S_parent ∩ S_requested`). |
| `GET /v1/auth/tokens` | List active token metadata visible to the caller (never secrets or hashes). |
| `DELETE /v1/auth/tokens/{token_id}` | Revoke a derived token and cascade revocation to all its descendants. |

### Async batch and DAG submit

Submit multi-step or multi-agent workloads to `/v1/batches` so Muse can schedule
ready steps for VRAM locality across all callers and pipe binary outputs
(`files.<field>.from_step`) server-side without base64 round-trips. See
[docs/SCHEDULING.md](docs/SCHEDULING.md).

| Endpoint | Purpose |
|---|---|
| `POST /v1/batches` | Enqueue 1–100 heterogeneous modality steps (with optional `depends_on`, `priority`, and `files.<field>.from_step` chaining). Returns `202` with a `batch_id`. |
| `GET /v1/batches` | List recent batches newest-first with aggregate `queued_steps` and `running_steps`. |
| `GET /v1/batches/{batch_id}` | Inspect batch state, per-step timings, inline JSON results, and binary output URLs. |
| `GET /v1/batches/{batch_id}/steps/{step_id}/output` | Download a finished step's raw output bytes with its original `Content-Type`. |
| `DELETE /v1/batches/{batch_id}` | Cancel all queued steps (and downstream dependents) in a batch. |

### Live status and diagnostics

When telemetry is enabled, `/.well-known/muse.json` advertises `status`
and `snapshot`. Use the returned URLs to discover support on a given server.
Check `auth.telemetry` at `/` for the access mode on your connection.

| Endpoint | Purpose |
|---|---|
| `GET /status` | Live models, workers, memory pools and recent events. Use `?model=whisper-base` or `?recent=0`. |
| `GET /snapshot.sqlite` | [Download a cached SQLite file](docs/TELEMETRY.md#offline-analysis) for offline queries. |
| `GET /dashboard` | Read-only status page with on-demand worker logs and selectable themes. |
| `GET /v1/telemetry/report` | Compare cold and warm requests by model and modality (`?window=24h`). |
| `GET /v1/telemetry/series` | Read a time series (`?metric=vram&window=1h`). |
| `GET /v1/telemetry/profiles` | Durable per-model cold/hot latency and actual/peak VRAM profiles (`?model=<id>`). |
| `GET /v1/telemetry/traces` | Find individual requests by `request_id`, `model`, `modality` or `errors_only`. |
| `POST /v1/telemetry/logs-ticket` | Issue a short-lived ticket for a browser log stream. |
| `GET /v1/telemetry/logs/{model}` | Read buffered worker output as JSON (`?limit=50`) or stream SSE (`?follow=true`). |

See the [telemetry API](docs/TELEMETRY.md#http-endpoints) for filters and retention.

The HTML/CSS/JS shell is public. Data and log endpoints require a bearer
token covering `telemetry` (`MUSE_TOKEN` or a scoped token). Set
`MUSE_TELEMETRY_ENABLED=false` to disable recording and remove the
dashboard and telemetry routes. See
[dashboard authentication](docs/TELEMETRY.md#dashboard-authentication).

```bash
export MUSE_TOKEN="$(openssl rand -hex 32)"
muse serve
# open http://localhost:6873/dashboard and paste the token in
```

For a trusted loopback-only server, anonymous read-only telemetry can be
opted into via `MUSE_ANONYMOUS_SCOPE='discovery | (telemetry & GET)'` (the
secure default remains `none`). The same endpoints project 1-to-1 to the
terminal:

```bash
muse status
muse telemetry report --window 24h
muse telemetry traces --window 6h --errors-only
muse telemetry series --metric vram --window 1h
muse telemetry logs kokoro-82m --limit 50
muse telemetry snapshot ./snapshot.sqlite
```

See [request telemetry and GPU working-set traces](docs/TELEMETRY.md) for
measurement semantics, export/prune commands, and historical recovery limits.

## MCP server

`muse mcp` connects a client to Muse over stdio or local Streamable HTTP.
Use `muse_describe` to pick a model, then call a tool generated from the live
capabilities and OpenAPI documents. The [discovery guide](docs/AGENT_DISCOVERY.md)
covers installation, file handling and access. `/llms.txt` includes a setup
command for the current server.

```bash
muse mcp                                  # stdio mode
muse mcp --http --port 8088               # Streamable HTTP, requires MUSE_TOKEN (or --token)
muse mcp --filter inference               # only inference tools (no admin)
muse mcp --filter admin                   # only admin tools (control panel)
muse mcp --server http://other:6873       # connect to a remote muse server
```

Set `MUSE_TOKEN` in the MCP process environment (or pass `--token`). The
client sends it for discovery, inference, and admin requests, and
`muse mcp --http` refuses to start without a token configured.

Claude Desktop config (`~/Library/Application Support/Claude/claude_desktop_config.json` on macOS, `%APPDATA%\Claude\claude_desktop_config.json` on Windows):

```json
{
  "mcpServers": {
    "muse": {
      "command": "uvx",
      "args": ["--from", "museq[mcp]>=0.70", "muse", "mcp"],
      "env": {
        "MUSE_SERVER": "http://localhost:6873",
        "MUSE_MCP_OUTPUT_DIR": "/Users/you/muse-output",
        "MUSE_TOKEN": "your-muse-token-here"
      }
    }
  }
}
```

Claude Desktop starts stdio servers with cwd `/`, so set
`MUSE_MCP_OUTPUT_DIR` to an absolute directory (without it, outputs go to
`~/muse-output`). With cwd `/` no path input is readable except files under
the output dir; to pass local files, set `MUSE_MCP_ALLOWED_PATH_PREFIXES` to
a colon-separated list of directories (it replaces the cwd default; the
output dir is always readable and writable, so outputs can be fed back in).

Use `--filter inference` to omit admin tools. Only `muse_search_models`
runs locally without a server token; `muse_list_models` requires discovery
access and management tools require admin access (`MUSE_TOKEN` or a scoped
token). Pull, enable and probe return a `job_id` to poll with `muse_get_jobs`.

## Architecture

- [Core](src/muse/core/) discovers modality packages and model scripts, owns
  the catalog and assembles model facts for clients.
- [Gateway and supervisor](src/muse/cli_impl/) route requests, manage worker
  lifetimes and schedule loads against separate RAM and VRAM budgets.
- [Modalities](src/muse/modalities/) own request formats, inference and
  response encoding. Their `DISCOVERY` declarations drive the public guides
  and MCP tools.
- [Model scripts](src/muse/models/) bind a backend, its dependencies and
  capabilities to a model ID. [Resolvers](docs/RESOLVERS.md) can create
  entries from a URI.

See [internals](docs/INTERNALS.md), [scheduling](docs/SCHEDULING.md),
[modality notes](docs/MODALITIES.md),
[writing a model script](docs/MODEL_SCRIPTS.md) and the
[contributor guide](AGENTS.md).

## License

Apache License 2.0; see [LICENSE](LICENSE).
