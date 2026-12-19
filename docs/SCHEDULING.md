# AI-first API design and locality-aware scheduling

Muse keeps its HTTP surface standard and decision-ready for LLM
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
   - Streaming SSE and raw binary I/O (WAV, PNG, MP4, GLB) stay clean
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
evicting warm GPU workers and paying a 20-60s cold load only for a worker
to return 404.

## Why client-side scheduling breaks down

A single sequential agent reading `/status` and `/v1/telemetry/profiles`
can already avoid thrashing by grouping its own calls: 10 TTS lines, then
5 SFX clips, then 10 Whisper transcriptions. That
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
| *When* and *what stays in VRAM*: cross-caller admission, wake order, co-residency, aging | Muse gateway (the shared queue) | `model_id`, `memory_gb`, `priority`, `wait_time` |

The scheduler has zero modality-specific logic. Speech, chat, vision, and
audio generation models are scheduled by the same four physical signals.

## One scheduler, two ways in

Muse has one scheduler: the gateway's shared queue. A caller reaches it
either with a direct request to a modality route or through
`POST /v1/batches`, which turns each step of a batch into such a request.

### The shared queue

Implemented in `src/muse/cli_impl/queueing.py` (`ConcurrencyGate`,
`CapacityNotifier`) and the gateway's admission path.

A model may declare `capabilities.max_concurrency` (else
`server.default_max_concurrency`). Requests beyond that cap wait their turn
for the model, first come first served.

When a request cannot be admitted because memory is held by other models or
a load is in progress, it parks on the gateway event loop for up to
`server.queue_timeout_seconds`. When capacity frees up (a request finishes,
an eviction completes, or a load settles), the notifier wakes waiters in
this order:

1. **Already resident.** Waiters whose model is loaded wake first, at no
   load cost.
2. **Fits without eviction.** Next come waiters whose `memory_gb` fits in
   free pool memory, smaller first, then older.
3. **One cold model.** Otherwise one model wins, by a score from its number
   of waiters, the highest `X-Muse-Priority` among them, and the age of its
   oldest waiter. A waiter older than 30 seconds wins over that score.

**`X-Muse-Priority`.** Any direct request may send `X-Muse-Priority:
<integer>`, -10 to 10, default 0 (clamped; a non-integer counts as 0). It
enters only the score in step 3, so it decides which cold model is loaded
next when several wait for memory. It does not reorder requests waiting
for a slot on one model (first come, first served), never preempts a
running request and never evicts a busy model. `/v1/batches` sends a step's
`priority` as this header.

`server.max_queue_depth` caps how many requests may wait per model; the
next one gets `503 queue_full`. A request that waits past the limit gets
`503 queue_timeout`. Both are `retryable: true` and carry the queue facts
(depth, limit, how long the request waited, and for a memory wait the
refusal it was blocked by); see
[errors and retries](AGENT_DISCOVERY.md#errors-and-retries) for every code.

The shared queue needs no API changes. OpenAI SDK clients, `curl`, MCP
bridges and independent agents all go through it.

### Batches: `POST /v1/batches`

Implemented in `src/muse/cli_impl/batches.py`. A batch is 1 to 100 steps.
Each step is an ordinary call to an existing modality route. The batch
runner holds the dependency graph, passes binary outputs from one step to
the next on the server, keeps results for polling, and cancels. It does
not schedule. The rules are:

1. A step is ready when every step it depends on has succeeded.
2. If a dependency fails, is skipped or is cancelled, the step is skipped.
3. A ready step is sent at once, as an ordinary request to the gateway,
   with its `priority` as the `X-Muse-Priority` header.
4. From then on the shared queue treats it exactly like a direct request
   to the same route. The batch runner has no ordering rules of its own.
5. A batch step does not time out in the shared queue and is not refused
   by `server.max_queue_depth`. It waits until it is served or its batch is
   cancelled. Waiting batch steps do not count toward the depth a direct
   request is checked against, so batches cannot crowd direct callers out.
   A server holds at most 100 batches of 100 steps.
6. On a model that declares no concurrency cap, batch steps run one at a
   time, so the rest wait in the shared queue rather than inside the worker.

The gateway knows a request is a batch step from a key that the in-process
dispatcher sets in the ASGI scope. No HTTP header can set it. The same mark
skips the gateway's auth check, because every step was authorized against
the submitting caller when the batch was accepted.

Why rule 6: a worker runs one inference per model at a time (its inference
lock). Twenty requests sent to it at once would queue inside the worker,
where the gateway cannot see them, and the later ones would hit the
gateway's forward timeout (300 s) while still waiting. A model with
`max_concurrency` set uses that cap for batch steps too.

#### Endpoints

| Method & path | Status | Purpose |
| --- | --- | --- |
| `POST /v1/batches` | `202 Accepted` | Accept a batch of 1 to 100 steps; returns `batch_id` and the initial step states. |
| `GET /v1/batches` | `200 OK` | List tracked batches with status summaries. |
| `GET /v1/batches/{batch_id}` | `200 OK` | Batch state, per-step states, timings, errors and output metadata. |
| `GET /v1/batches/{batch_id}/steps/{step_id}/output` | `200 OK` | A finished step's raw response body with its original `Content-Type`. |
| `DELETE /v1/batches/{batch_id}` | `200 OK` | Cancel every step that has not finished. |

#### Step schema

```json
{
  "steps": [
    {
      "id": "line1",
      "method": "POST",
      "path": "/v1/audio/speech",
      "priority": 2,
      "body": {"model": "kokoro-82m", "voice": "af_heart", "input": "First narration line."}
    },
    {
      "id": "align1",
      "method": "POST",
      "path": "/v1/audio/alignments",
      "body": {"model": "qwen3-forced-aligner-0.6b", "text": "First narration line.", "language": "en"},
      "files": {"file": {"from_step": "line1", "filename": "line1.wav"}}
    }
  ]
}
```

Step fields:

- `id`: unique within the batch (default `step-<n>`).
- `method`, `path`: a discovered modality route. Query parameters go in
  `query`.
- `body`: the JSON payload, or the multipart form fields when `files` is
  present.
- `files`: optional. Each entry names an upstream step whose raw output is
  sent as that multipart file. It implies a dependency.
- `depends_on`: optional list of step ids that must succeed first.
- `priority`: optional integer, sent as `X-Muse-Priority` (clamped to
  -10..10 by the gateway).

`POST /v1/batches` rejects a malformed batch at once, before running any
step: bad shape, too many steps, duplicate or invalid ids, an unknown step
reference, a dependency cycle, or a `(method, path)` that matches no
modality route (`404` or `405`, using the gateway's own route table). Model
problems (unknown, disabled, wrong modality) are found by the gateway when
the step runs and show up as that step's failure, with the gateway's error
code in `error` and its whole error object (`retryable`, any
`retry_after_seconds`, the facts) in `error_detail`.

#### Server-side binary chaining

`files: {"file": {"from_step": "line1", "filename": "line1.wav"}}` passes
a binary output between steps inside the gateway. The calling agent never
downloads, encodes or re-uploads intermediate audio, image or video.

#### Example `curl` workflow

```bash
set -euo pipefail
base=${MUSE_SERVER:-http://127.0.0.1:8000}
auth=(-H "Authorization: Bearer $MUSE_TOKEN")

# 1. Submit a multi-step DAG with server-side binary chaining
batch_id=$(curl -fsS -X POST "$base/v1/batches" \
  "${auth[@]}" \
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

# 2. Inspect batch progress (or list all batches with GET /v1/batches)
curl -fsS "${auth[@]}" "$base/v1/batches/$batch_id" | jq '{state, steps: (.steps | map({id, state}))}'

# 3. Download raw step outputs once completed
curl -fsS "${auth[@]}" "$base/v1/batches/$batch_id/steps/line1/output" --output line1.wav
curl -fsS "${auth[@]}" "$base/v1/batches/$batch_id/steps/align1/output" | jq .

# 4. Cancel a batch (optional)
curl -fsS -X DELETE "${auth[@]}" "$base/v1/batches/$batch_id"
```

#### Limits and trade-offs

- **Bounded retention and artifact memory cap.** Completed batches and
  buffered step outputs are held in gateway memory under strict retention,
  per-step output (64 MiB; larger outputs fail with `step_output_too_large`),
  and total byte ceilings. Fetch outputs promptly after completion; old
  batches are reaped and oversized artifacts are bounded to protect gateway
  RAM.
- **In memory, not durable.** Restarting `muse serve` discards batches
  and their outputs. Use an external workflow engine for durable retries.
- **Cancellation.** `DELETE /v1/batches/{batch_id}` cancels every step that
  has not finished, including steps waiting in the shared queue or running
  in a worker. A worker may finish a step it already started, but the
  result is dropped.
- **Direct requests or a batch.** Use direct requests for interactive or
  streaming calls and drop-in SDK clients. Use `POST /v1/batches` for
  dependent steps, fan-out and server-side binary chaining.

## Related documents

- [Agent discovery and model provenance](AGENT_DISCOVERY.md): `/llms.txt`,
  `/v1/capabilities`, `/status`, and MCP integration.
- [Runtime internals](INTERNALS.md#request-queueing): `LoadDirector`,
  memory admission, eviction policies, and `ConcurrencyGate`.
- [Telemetry](TELEMETRY.md): `/v1/telemetry/profiles`, request traces,
  and offline `/snapshot.sqlite` exports.
