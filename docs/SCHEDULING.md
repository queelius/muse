# AI-first API design and locality-aware scheduling

Muse keeps its primitive HTTP surface standard and decision-ready for LLM
callers while handling physical memory scheduling in the gateway. Agents
decide *what* work to run and *why*; Muse decides *when* models load and
*what* stays resident across all callers.

## AI-first API philosophy

Three design choices shape the gateway surface:

1. **Bare-bones human admin surface.** Human operators get a read-only
   status and log page (`GET /dashboard`), `muse status`, and a 1-to-1
   HTTP-to-CLI projection (`muse telemetry report|traces|series|profiles|logs|snapshot`).
   Muse intentionally avoids per-modality CLI verbs and complex workflow
   builder UIs; orchestration belongs to code and agents.
2. **In-distribution modality endpoints as primitives.** Inference stays on
   familiar, strongly typed routes (`/v1/audio/speech`,
   `/v1/chat/completions`, `/v1/audio/transcriptions`, `/v1/embeddings`,
   etc.) instead of a generic RPC wrapper:
   - Pretrained LLMs already know these request/response shapes zero-shot.
   - Per-route OpenAPI schemas stay small and easy to validate.
   - Existing OpenAI/Cohere SDKs, `curl`, and generated MCP tools work
     unmodified.
   - Streaming SSE and raw binary I/O (WAV, PNG, MP4, MIDI, GLB) stay clean
     without base64 envelope overhead on every call.
3. **Decision-ready context in one fetch plus self-correcting errors.**
   Read-only endpoints expose everything a caller needs to plan without
   starting a worker:
   - `GET /llms.txt` and `GET /v1/capabilities` list routes, enabled models,
     declared `memory_gb`, and any `unservable_reason`.
   - `GET /status` reports live residency, per-pool `loadable_gb`, active
     request counts, queue depths, and remaining idle time.
   - `GET /v1/telemetry/profiles` exposes durable per-model, per-pool
     `cold_load_ms`, `hot_p50_ms`, `hot_p95_ms`, `actual_vram_gb`, and
     `peak_vram_gb` persisted beyond the rolling telemetry window.

Before taking a queue slot or cold-loading a worker, the gateway validates
`(method, path)` and `(model, modality)` against discovered modality
declarations:

| Failure | HTTP status & code | Agent recovery hint |
| --- | --- | --- |
| Unknown route path | `404 not_found` | Names closest discovered routes and points to `/llms.txt` / `/v1/capabilities`. |
| Disallowed HTTP method | `405 method_not_allowed` | Includes an `Allow` header with valid methods for that path. |
| Model / route modality mismatch | `400 modality_mismatch` | Names the model's actual modality and its valid routes. |

Pre-load validation prevents a mistyped URL or mismatched model from
evicting warm GPU workers and paying a 20–60s cold load only for a worker
to return 404.

## Why client-side scheduling breaks down

A single sequential agent reading `/status` and `/v1/telemetry/profiles`
can already avoid thrashing by grouping its own calls—for example, running
10 TTS lines, then 5 SFX clips, then 10 Whisper transcriptions. That
"dumb server, smart agent" model breaks in two common situations:

- **Multi-agent blind spots.** Independent agents read point-in-time
  `/status` snapshots and cannot see each other's queued or upcoming calls.
  Agent A loads a 12 GiB image model while Agent B finishes a 10 GiB LLM
  call; on the next turn each evicts the other, creating eviction ping-pong
  that spends most of wall-clock time reloading weights.
- **Dynamic execution.** Real runtimes drift from static estimates: a step
  finishes early or stalls, new requests arrive while a model is already
  warm, or a small model fits in free VRAM alongside a large resident.
  A priori client schedules go stale as soon as runtime state diverges.

## Division of labor

Muse stays **semantically dumb and physically locality-aware**:

| Responsibility | Owner | Inputs used |
| --- | --- | --- |
| *What* and *why*: model and quality selection, interactive vs. batchable intent, step dependencies, relative priority, quality vs. co-residency tradeoffs | AI agent / client | Task requirements, `/v1/capabilities`, `/v1/telemetry/profiles`, `/status` |
| *When* and *what stays in VRAM*: cross-caller admission, wake order, co-residency packing, eviction amortization, anti-starvation | Muse gateway | `model_id`, `memory_gb`, `priority`, `wait_time` |

The scheduler has zero modality-specific logic. Speech, chat, vision, and
audio generation models are scheduled by the same four physical signals.

## Two-layer scheduling architecture

Muse combines two complementary mechanisms: transparent locality-aware
queueing on existing synchronous routes, and an explicit async batch/DAG
queue for multi-step or multi-agent work.

### Layer 1: Locality-aware capacity queueing

Implemented in `src/muse/cli_impl/queueing.py`
(`CapacityNotifier.arm_waiter`) on the standard synchronous
inference routes.

When a request cannot be admitted immediately because another model holds
the pool or is mid-load, it parks on the gateway event loop within
`server.queue_timeout_seconds`. When capacity frees up (a request finishes,
an eviction completes, or a load settles), the notifier ranks waiting
callers instead of waking them blindly or strictly FIFO:

1. **Already resident.** Prefer waiters whose target `model_id` is already
   loaded, draining warm backlog at zero load cost.
2. **Fits without eviction.** Next, prefer waiters whose `memory_gb` fits
   within currently free pool memory (`loadable_gb`), packing co-resident
   models without disturbing active/warm neighbors.
3. **Highest locality and urgency score.** When eviction is required, score
   waiting models by queued waiter count (`queued_backlog`), caller
   `priority`, and linearly aged `wait_time`.

Linear aging guarantees progress: even under a steady stream of resident or
small-model requests, a long-waiting request for a cold or large model
steadily accumulates score until it wins the next slot before timing out.

Layer 1 requires **zero API changes**. Unmodified OpenAI SDK clients,
`curl` scripts, MCP bridges, and independent agents benefit automatically.

### Layer 2: Async locality-scheduled batch/DAG queue (`POST /v1/submit`)

Implemented in `src/muse/cli_impl/submit.py`. Layer 2 lets callers hand
Muse a graph of 1–100 heterogeneous steps referencing existing modality
routes so the gateway can schedule across *all* pending batches from *all*
agents at once.

#### Endpoints

| Method & path | Status | Purpose |
| --- | --- | --- |
| `POST /v1/submit` | `202 Accepted` | Validate and enqueue a 1–100 step batch/DAG; returns `batch_id` and initial step states. |
| `GET /v1/submit` | `200 OK` | List tracked batches with status summaries. |
| `GET /v1/submit/{batch_id}` | `200 OK` | Inspect batch state, per-step statuses, timings, errors, and output metadata. |
| `GET /v1/submit/{batch_id}/steps/{step_id}/output` | `200 OK` | Download a completed step's raw response body with its original `Content-Type`. |
| `DELETE /v1/submit/{batch_id}` | `200 OK` | Cancel pending/running steps in the batch and release retained outputs. |

#### Step schema and upfront validation

Each step targets an existing Muse endpoint:

```json
{
  "priority": 0,
  "steps": [
    {
      "id": "line1",
      "method": "POST",
      "path": "/v1/audio/speech",
      "body": {
        "model": "kokoro-82m",
        "voice": "af_heart",
        "input": "First narration line."
      }
    },
    {
      "id": "line2",
      "method": "POST",
      "path": "/v1/audio/speech",
      "body": {
        "model": "kokoro-82m",
        "voice": "af_heart",
        "input": "Second narration line."
      }
    },
    {
      "id": "sfx1",
      "method": "POST",
      "path": "/v1/audio/sfx",
      "body": {
        "model": "stable-audio-open-1.0",
        "prompt": "soft page turn",
        "duration": 2.0
      }
    },
    {
      "id": "align1",
      "method": "POST",
      "path": "/v1/audio/alignments",
      "depends_on": ["line1"],
      "body": {
        "model": "qwen3-forced-aligner-0.6b",
        "text": "First narration line.",
        "language": "en"
      },
      "files": {
        "file": {
          "from_step": "line1",
          "filename": "line1.wav"
        }
      }
    }
  ]
}
```

Step fields:

- `id` — unique step identifier within the batch.
- `method`, `path` — any discovered Muse modality route.
- `body` — JSON payload (or multipart form fields when `files` is present).
- `files` — optional multipart file map; entries may reference an upstream
  step's raw output via `{"from_step": "<step_id>", "filename": "..."}`.
- `depends_on` — optional list of upstream step IDs that must succeed first
  (`from_step` references imply a dependency as well).
- `priority` — optional per-step (or batch-default) priority hint.

`POST /v1/submit` validates the entire batch synchronously before
enqueueing anything:

1. Step count is within `1..100` and step IDs are unique.
2. Every `(method, path)` matches a discovered modality route (`404`/`405`
   with the same self-correcting hints as sync requests).
3. Every resolved model exists, is enabled, and matches the route's
   modality (`400 modality_mismatch` or `404`/`409`).
4. All `depends_on` and `from_step` targets exist and the dependency graph
   is acyclic (cycles are rejected with `400`).

#### Server-side binary chaining

Using `files: {"file": {"from_step": "line1", "filename": "line1.wav"}}`
pipes binary outputs between steps inside the gateway. The calling agent
never downloads, base64-encodes, or re-uploads intermediate audio, image,
or video artifacts through its own context window.

#### Online greedy locality scheduler

The batch scheduler operates globally across all ready steps (dependencies
satisfied) from all submitted batches and all agents:

1. **Dispatch resident work immediately.** Any ready step whose `model_id`
   is already resident runs right away (respecting per-model concurrency).
2. **Pack zero-eviction co-residents.** Ready steps for cold models that fit
   in currently free pool memory (`loadable_gb`) load without evicting
   warm models.
3. **Drain highest-value cold model on eviction.** When an eviction is
   necessary, the scheduler selects the queued model with the highest
   combined score from ready step count, priority, and wait-age
   anti-starvation, loads it once, and drains every ready step targeting
   that model across *all* agents—including steps that arrive or become
   ready while the model is warm.

If Agent A submits 4 Kokoro lines and 2 Whisper checks while Agent B
submits 6 Kokoro lines and 3 Whisper checks, Muse loads Kokoro once for
all 10 lines, then loads Whisper once for all 5 checks.

#### Example `curl` workflow

```bash
set -euo pipefail
base=${MUSE_SERVER:-http://127.0.0.1:8000}

# 1. Submit a multi-step DAG with server-side binary chaining
batch_id=$(curl -fsS -X POST "$base/v1/submit" \
  -H 'Content-Type: application/json' \
  -d '{
    "steps": [
      {
        "id": "line1",
        "method": "POST",
        "path": "/v1/audio/speech",
        "body": {"model": "kokoro-82m", "voice": "af_heart", "input": "Hello from Muse."}
      },
      {
        "id": "align1",
        "method": "POST",
        "path": "/v1/audio/alignments",
        "depends_on": ["line1"],
        "body": {"model": "qwen3-forced-aligner-0.6b", "text": "Hello from Muse.", "language": "en"},
        "files": {"file": {"from_step": "line1", "filename": "line1.wav"}}
      }
    ]
  }' | jq -er '.batch_id')

# 2. Inspect batch progress (or list all batches with GET /v1/submit)
curl -fsS "$base/v1/submit/$batch_id" | jq '{status, steps: (.steps | map({id, status}))}'

# 3. Download raw step outputs once completed
curl -fsS "$base/v1/submit/$batch_id/steps/line1/output" --output line1.wav
curl -fsS "$base/v1/submit/$batch_id/steps/align1/output" | jq .

# 4. Cancel a pending/running batch (optional)
curl -fsS -X DELETE "$base/v1/submit/$batch_id"
```

Add `-H "Authorization: Bearer $MUSE_INFERENCE_TOKEN"` when the gateway
requires inference authentication.

#### Limits and trade-offs

- **Bounded retention and artifact memory cap.** Completed batches and
  buffered step outputs are held in gateway memory under strict retention
  and total byte ceilings. Fetch outputs promptly after completion; old
  batches are reaped and oversized artifacts are bounded to protect gateway
  RAM.
- **In-memory, non-durable queue.** `POST /v1/submit` is a locality
  scheduler, not a persistent workflow database. Restarting `muse serve`
  discards queued batches and cached step outputs. Use an external workflow
  engine if you need durable retries across host reboots.
- **Cancellation semantics.** `DELETE /v1/submit/{batch_id}` marks
  unstarted steps cancelled immediately and skips their downstream
  dependents. Steps already forwarded to a worker cancel best-effort and
  release resources when the in-flight call settles.
- **Choosing Layer 1 vs. Layer 2.** Use the standard synchronous endpoints
  (Layer 1) for interactive/streaming responses, single calls, and drop-in
  OpenAI SDK clients. Use `POST /v1/submit` (Layer 2) for multi-step DAGs,
  fan-out batches, server-side binary chaining, or multi-agent workloads
  contending for the same GPU.

## Related documents

- [Agent discovery and model provenance](AGENT_DISCOVERY.md) — `/llms.txt`,
  `/v1/capabilities`, `/status`, and MCP integration.
- [Runtime internals](INTERNALS.md#request-queueing) — `LoadDirector`,
  memory admission, eviction policies, and `ConcurrencyGate`.
- [Telemetry](TELEMETRY.md) — `/v1/telemetry/profiles`, request traces,
  and offline `/snapshot.sqlite` exports.
