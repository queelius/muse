# Runtime internals

## How discovery reaches clients

Each modality declares `DISCOVERY` next to its router. The gateway reads
the declarations, combines them with catalog facts and takes a snapshot
of the load director. It probes hardware outside the director lock.
`/v1/capabilities` includes model options such as saved voices. The JSON
root and Markdown guides skip that extra disk work. Their public access
modes depend on the requesting peer and the configured authentication.

For a route that only some models can serve, set `requires_any` to a
nonempty list of public `supports_*` flags in the route declaration.
Set `supported_by_default: True` only when the handler also treats a
missing flag as supported. Keep the model checks in the handler. These
declarations inform the guides, Swagger, the dashboard and MCP clients.

`agent_routes.merge_openapi` builds the inference schemas over an empty
registry and applies the gateway's `model` rules. A raw-body handler can
supply `openapi_extra` while keeping the same parser at runtime. See
[agent discovery](AGENT_DISCOVERY.md) for the client workflow.

## Device placement

**Which GPU (`server.gpus`).** `memory_probe.configured_gpus()` is the one
resolution rule: the cards named by `server.gpus` (index or UUID, in that
order), else every NVIDIA card in index order, both limited to the cards an
operator-set `CUDA_VISIBLE_DEVICES` allows (NVML ignores that variable, so
muse applies it). A missing or malformed entry raises `GpuConfigError`;
`run_supervisor` calls it at boot and returns 2. The result is cached per
setting value and environment. `gpu_pools()` names the accounting pools:
`["cuda"]` for zero or one card, else `cuda:<position>`. `gpu_free_gb(card)`
and `gpu_total_gb(card)` take a position or pool and default to the first
card; `_MemoryProbeAdapter.gpu_total_gb()` with no card is the largest card,
which bounds servability. `LoadDirector._choose_gpu_locked` places a GPU
load: first card that fits without eviction, else first card where idle
models on that card cover the gap, else a capacity error with per-card
shortfalls (message and `details.pools`): `model_too_large_for_device` when
the model exceeds every card's capacity, `memory_busy` when muse work in
progress holds the memory, else `insufficient_memory`. A model that would join a shared worker is restricted
to that worker's card (`operations.shared_worker_gpu_pool`, passed in as
`gpu_affinity_fn`). The placed pool travels as `WorkerSpec.gpu_pool`;
`spawn_worker`, the probe child (`probe._probe_child_env`, first card) and
`llama-server` get `CUDA_VISIBLE_DEVICES=<uuid>` and `MUSE_GPUS=<uuid>` via
`memory_probe.gpu_child_env`, which leaves an empty `CUDA_VISIBLE_DEVICES`
alone. Catalog measurements stay keyed `cuda`. The telemetry sample sums
free and used VRAM over the cards; `/status` pools and
`server.logistics.gpus` report each card. Multi-card behaviour is tested
with simulated cards only. Pinning a model to one card is not implemented.

**GPU-layers pin (v0.56.0, GGUF only).** `muse models set-gpu-layers <id> <N>`
(N >= 0), `--all` (all layers on GPU, i.e. -1; a bare `-1` positional is not
shell-passable through click), or `--clear` writes a top-level catalog
`gpu_layers_override` (the `device_override` pattern): llama.cpp `n_gpu_layers`,
-1 = all layers on GPU, 0 = pure CPU, N > 0 = a static GPU/CPU layer split for
GGUFs bigger than VRAM. Precedence: pin > `capabilities.n_gpu_layers` > runtime
default (-1). Refuses non-GGUF models (other runtimes silently ignore the kwarg).
Takes effect on next cold load; run `muse models probe <id>` after pinning
so admission sizing measures the split's real (smaller) VRAM peak. The
probe honors the pin automatically (it constructs via `load_backend`).

**Managed GGUFs.** Current `hf://` and `file://` GGUF chat pulls use
`LlamaServerModel`. Its supervised `llama-server` binary is selected by
the `llama_server.*` settings. GGUF decision models use the separate
wheel settings below.

Whether an `auto` GGUF chat model offloads to a GPU comes from
`llama-server --list-devices` (`muse.core.llama_server.probe_llama_server`).
Only the entries under `Available devices:` count. A CUDA build on a host
without a card logs `failed to initialize CUDA` and lists `(none)`, so the
model is placed on the CPU. A reading (a GPU backend, or no GPU) is reused
for 30 s while the binary and its device environment are unchanged.
Concurrent callers share one probe. A failed probe (timeout, nonzero exit)
is never reused and places the model on the CPU.

**CUDA llama-cpp-python wheels (v0.62.1).** pip's source build is CPU-only
without `nvcc`. `install.llama_cpp_wheel: cu130` (env `MUSE_LLAMA_CPP_WHEEL`)
makes `muse pull` / `muse models refresh` install llama-cpp-python
binary-only from the abetlen cu130 index, capped at the verified version in
`muse.core.llama_cuda.WHEELS`, plus `nvidia-cuda-runtime`/`nvidia-cublas`
(`pip_install.pip_install_commands`; a same-version CPU build is force-reinstalled
`--no-deps`). The cap is folded into the requirement (`>=0.2.90,<=0.3.33`): a separate
`<=` requirement makes pip download the newest ~800 MB wheel first. The wheel step
uses `--no-cache-dir` because the index serves signed one-off URLs pip never reuses. The wheel does not ship libcudart/libcublas and its RPATH is
`$ORIGIN`, so `llama_cuda.prepare_llama_cpp()` dlopens them RTLD_GLOBAL from
`site-packages/nvidia/*/lib` before `import llama_cpp` (the decision runtime's
`_ensure_deps`, `placement.native_gpu_offload/backend`, and the supervisor's
`_QUERY` capability script, which also adds them to its cache identity).
With `cpu_only=True` (a cpu placement or 0 GPU layers) it first sets
`CUDA_VISIBLE_DEVICES=""`: a CUDA build otherwise allocates VRAM and offloads
host matmuls even at `n_gpu_layers=0`. No-op for CPU builds. See
[Python bindings](CHAT_COMPLETION.md#gpu-builds-of-llama-cpp-python).

## Shared storage

`muse.core.venv_dedupe` hardlinks content-identical
(SHA-256 + size + mode + uid) regular files >= 64 KiB under each model venv's
`site-packages` (never `bin/`, `__pycache__`, dot-prefixed transaction
workspaces, or files changed in the last 60s), via link-to-temp + rename after
re-checking both files' stat and comparing their bytes (the digest cache in
`venv-digests.json` only groups candidates and is pruned to live inodes); the
linked name must still be the keeper's inode. A venv with a live
`.<name>.transaction-*` workspace is skipped: a refresh or re-pull runs pip in
the canonical path. Safe because pip unlinks before writing installed files,
which is also why `venv_transaction` hardlinks those same files
(`venv_dedupe.is_package_file`) instead of copying when it clones a venv, so
re-pulls keep dedupe's links and need far less free space.
`muse storage dedupe [--dry-run]` also checks SHA-256 blobs across
Muse-owned weight repositories. `storage.dedupe_weights` controls the
automatic pass after a pull. See [storage](STORAGE.md) for eligibility.

For venvs, `dedupe_after_install` runs an
`only=<venv>` pass after each successful pull/refresh (`storage.dedupe_venvs`,
default true; never fails the install). Saves disk and shared-library page
cache, not VRAM. First pass on the dev host: 118.5 GiB of 154 GiB.
`muse.core.hf_seed.seed_repo` hardlinks SHA-verified shared-HF-cache blobs
(`HF_HUB_CACHE`) into `<catalog_dir>/weights` before cache-mode downloads (bundled
`snapshot_download` and resolver `resolved.download`), so huggingface_hub reuses
them by etag name instead of re-downloading; `drop_unused_seeds` removes the ones
the snapshot did not reference. It links first and verifies the linked inode,
links only blobs this user owns (clearing group/world write, since the inode is
shared), honors trailing-`/` patterns like huggingface_hub, and reads only the
pinned revision's snapshot when present. Resolver plugins pass their download
allow-list as `ResolvedModel.allow_patterns` (the GGUF plugin's names only the
chosen quant), so seeding hashes only what the pull will fetch. `muse doctor storage` names catalog models still
loading from the shared cache (`StorageReport.shared_hf_models`): pre-0.61 pulls
with no provenance receipt, which are unservable until re-pulled.
The chat HF resolver caps the active `context_length` at 8192 and records the
trained maximum as `max_context_length` (it used to size the KV cache for the
full trained context: Qwen3-0.6B 6.65 GB -> 1.66 GB VRAM).
Known limitation: a split model occupies both VRAM and host RAM, but the
director accounts it against its resolved device's pool only -- the
Tier-1 static-offload simplification (automatic offload was evaluated and
rejected; see [docs/HISTORY.md](HISTORY.md) for the archived GPU-layers pin
design spec).

## Lazy loading and memory pressure

A speech, image and text workflow can use more models than one machine
can hold at once. `muse serve` starts with zero workers. An enabled model
can receive requests, and its first request loads it into a worker.
Keeping frequently used models resident avoids repeating worker startup,
weight reads and device transfers.

The supervisor checks the configured memory pool for each load.
`server.eviction_policy` controls which idle models in that pool make room.

- `lru` (default) unloads the least recently used eligible model first.
- `fewest` chooses the smallest model estimated to cover the current
  shortfall. If none covers it, Muse chooses the largest eligible model.
  Older models win size ties. This can preserve several small models at
  the cost of reloading a large one later.

During pressure eviction, an active request protects every model in
its worker because a fallback restart would interrupt that request.
Models in other workers remain eligible.

After each unload the director checks live capacity again. A shared
pipeline can free less memory than its estimate. Only a configured budget
can prove from accounting alone that every eligible unload would still
leave too little room. In that case the gateway waits for transient
pressure to clear within the queue deadline. Idle expiration
and emergency OOM recovery keep their own selection rules.

Run `python -m scripts.bench.bench_residency` for a
[comparison on synthetic traces](benchmarks/2026-12-12-residency.md).

### How a request acquires a model

`SupervisorState` holds a `LoadDirector`. The gateway can acquire a
resident worker directly. A cold request follows three phases.

1. Under the director lock, check existing loads, free memory, budget,
   headroom and eviction candidates. Reserve space for the load.
2. Outside the lock, finish any required unloads, start the worker or add
   the backend to a compatible worker, then check readiness.
3. Commit the `LoadEntry` under the lock and notify same-model waiters.
   Each acquired request holds a reference until forwarding ends, including
   streaming and disconnect cleanup.

The gateway moves blocking acquisition off the event loop. Requests for
the same cold model share an asynchronous result. A waiter receives the
loader's failure or acquires its own reference after success. Cancelling
one waiter leaves the shared load running. If a cancelled request's
acquisition succeeds later, its cleanup releases that reference.
The director also uses a `threading.Event` in `InFlightLoad` for callers
such as admin warmup.

Different cold models can load concurrently. Each fit check accounts for
same-pool reservations. This can temporarily count memory already allocated
by a worker, so it can delay admission. Concurrent allocation also makes a
change in free memory hard to attribute to one model.

### Placement and load estimates

For automatic placement the supervisor uses a live NVML reading when
available. If it needs PyTorch for CUDA or ROCm detection, it reuses an
existing import or queries a short-lived child running the same Python.
The runtime verdict is cached for that interpreter and device visibility.
Live free memory is sampled independently. If the child cannot run,
the supervisor falls back to an in-process check.

`muse.core.memory_probe`
wraps `pynvml.nvmlDeviceGetMemoryInfo` (GPU) and
`psutil.virtual_memory().available` (CPU). `nvidia-ml-py` is a soft
dep under `[server]`: when missing (CPU-only host, AMD GPU, driver
mismatch) `gpu_free_gb()` returns None and GPU loads either fall back
to a declared `MUSE_GPU_BUDGET_GB` cap or 503 with `unservable_reason`.
For an eligible isolated load, the director compares free memory before
and after loading. A larger observation can raise the catalog's recorded
peak for that pool. It cannot lower the declared estimate.

`_has_memory_data` in `src/muse/cli_impl/supervisor.py` chooses a
load estimate in this order.

1. Take the larger of `capabilities.memory_gb` and the measurement for
   the target pool. Without a declaration, prefer that pool's measurement,
   then fall back to another device's measurement.
2. For a LoRA with no estimate, look up `capabilities.base_model` by
   catalog ID or Hub repo. Use the base's measured or declared memory.
   The base's entire download can substantially exceed its resident
   memory when the runtime offloads weights.
3. Estimate from weights in `local_dir`. Count the selected GGUF variant
   and its shards. For other formats the scan groups equivalent weight
   variants and ignores unrelated files. Disk size cannot predict the
   cost of activations, caches and other requests.
4. Without a usable estimate, the model receives an `unservable_reason`.
   The gateway rejects a cold request before starting a worker.

`backfill_manifest_memory` supplies the estimate on the request path.
The supervisor checks whether the model can fit an empty device. The
director then checks whether it can fit alongside current work.

### Memory accounting and discovery

For each pool, subtract resident and shutting-down models from the
configured budget. Take the smaller of this remainder and live free
memory, subtract headroom and pending load reservations, and clamp the
result to zero. If only one source is available, use that source.
See the [server settings](CONFIG.md#server) for defaults and overrides.

`GET /v1/capabilities` reports the result under `server.logistics` as
`ram_loadable_gb` and `vram_loadable_gb`. The root JSON and Markdown
guides use the same calculation. Another request can change this snapshot
before a load begins. Discovery samples hardware outside the director
lock. The Markdown guides and JSON root skip the saved-voice option scan.
See [agent discovery](AGENT_DISCOVERY.md).

### Catalog state and warmup

`muse models list` reports five states.

| State | Meaning |
|---|---|
| `enabled_loaded` | Enabled and resident on a worker. |
| `enabled_unloaded` | Enabled and cold. The next inference request can trigger a load. |
| `disabled` | Pulled but disabled. An explicit inference request returns `409 model_disabled`. |
| `recommended` | Listed in the curated catalog, awaiting installation. |
| `available` | Discovered model script outside the curated list, awaiting installation. |

Use `muse models warmup <id>` or `POST /v1/admin/models/{model_id}/warmup`
to load a model ahead of traffic. Warmup takes no request reference.
An idle model can be evicted immediately under pressure.
Repeating warmup on a loaded model leaves its LRU timestamp unchanged.

`muse pull` normally runs a probe to load the backend and perform a sample
inference. A failure, including a timeout or an `inference_error` in the
probe record, fails the pull and disables the installed entry. Its weights
and environment remain available. After addressing the error, run
`muse models probe <id>` and `muse models enable <id>`.
Use `--no-probe` to prepare a model for another device. This leaves the
entry enabled and the scheduler uses the best available estimate.

`enabled` is a catalog setting. `loaded` reports runtime state.
`load_model_into_worker` and `unload_model_from_worker` change residency
without changing the enabled flag. Explicit admin enable and disable
operations update the catalog as well.

### Sharing workers

Models with the same catalog `python_path` already share one worker.
To add a model, Muse reserves its idle siblings and asks the running
worker to load only the new backend. The worker must confirm its nonce,
the requested model and the presence of the siblings. Otherwise Muse
falls back to restarting the worker with the complete model list.
`server.colocate_workers` controls additional sharing across environments
for compatible LoRA families, llama-server proxies and weightless tools.

Catalog format stays backward-compatible. `measurements.<device>.peak_bytes`
gains self-healing semantics (passively updated on every cold load),
and older muse readers ignore unknown fields. `/v1/models` gains
`loaded: bool`, `last_loaded_at: iso8601 | null`, and `unservable_reason:
str | null` per entry, plus the OpenAI-compat `created: int` (a stable
`0`; muse has no per-model creation time) and `owned_by: str` (the HF org
slug from `hf_repo`, else `"muse"`) added in v0.47.4 so strict OpenAI SDK
clients that validate the model-object shape accept it. The OpenAI-shape
envelope is otherwise unchanged. All these fields are written *after* the
`capabilities` splat in `build_model_entry`, so a manifest can never
clobber the authoritative `id`/`object`/`created`/`owned_by`/`loaded`
keys.

### Reporting live model state

The gateway unions worker reports with enabled catalog entries when
serving `/v1/models` and `/health`. A freshly started gateway can list
models without running a worker. The gateway fills in `last_loaded_at`
from the director's resident entries. A worker alone lacks that history
and reports `null`.

`validate_catalog_at_boot` and `revalidate_servability` check the
environment, artifact provenance, memory estimate and placement. On
production hosts the permanent fit check uses total device memory capped
by the configured budget, with headroom deducted. When measurement is
unavailable, an explicit GPU budget can supply a ceiling. Current free
memory is a separate, transient input to admission.

A new probe, a repaired environment or a fresh pull can clear an
`unservable_reason` without a supervisor restart. The gateway rejects
a model that cannot fit even on an empty device before evicting any
resident models. A null reason means the prerequisites passed. Worker
startup and inference can still fail.

### Locking


- `state.director.lock` (RLock) guards in-memory mutations of the
  loaded set, in_flight_loads, and the recent_decisions deque. Held
  during decision and commit phases of `acquire`; released around the
  long-running worker spawn / wait.
- Admin operations (`load_model_into_worker`, `disable_model`,
  `unload_model_from_worker`) plan their mutations under `state.lock`,
  release the lock before slow worker spawn or shutdown, then reacquire
  to commit. Same plan-then-execute pattern as the existing admin
  endpoints; lets `acquire` and admin endpoints share the runtime
  without serializing on slow I/O.
- `catalog._CATALOG_WRITE_LOCK` serializes the read-modify-write on
  `measurements` across observed-peak writebacks for *different* models
  (and every other catalog RMW), so catalog.json round-trips stay atomic.

### Sharing cards with other programs

`server.gpu_claims` turns this on. Two files hold it:

- `muse/core/gpu_claims.py` has the claim files, the rules and the
  `gpu-claim` command. It imports only the standard library, because
  programs that cannot import Muse carry a copy. Every copy must agree with
  `tests/core/gpu_claims_cases.json`. Change the two together.
- `muse/cli_impl/gpu_share.py` connects the rules to the load director.

The director treats other programs as a second GPU budget that moves. The
limit is a total for all of Muse on one card, so residents and loads in
progress are subtracted from it, as they are from `server.gpu_budget_gb`.
The director reads it from memory under its own lock. A watcher thread
refreshes it every second from the files and NVML.

The limit alone cannot stop two programs from taking the same room, so the
claim itself is taken under a file lock just before the worker starts. If
another program was faster, the load is refused and the fresh limit is
stored first, so that the retry waits in the queue and does not loop. For
the same reason both checks use one place in the queue for all of Muse: the
time its first waiting load was refused.

A model whose worker does not stop is posted as `stay` for a minute, so that
another idle model leaves in its place.

Claims carry the supervisor's process number. A claim whose process is gone,
or whose number now belongs to a newer process, is ignored, so a crash never
leaves a card locked. If NVML cannot be read, Muse keeps its last limit and
unloads nothing.

### Idle eviction

The idle sweeper checks models every 30 seconds by default. It reads
`capabilities.idle_timeout_seconds` from the manifest, falling back to
`server.idle_timeout_seconds` (600 seconds). A nonpositive timeout disables
expiry for that model. Setting the global default to zero still allows
explicit model timeouts and memory-pressure eviction.

Before unloading, the director checks that the entry is unchanged,
idle and past its deadline. It skips workers in transition.
An eviction reservation remains in the memory accounting until shutdown
finishes. A failed unload is recorded and reconciled before the memory
can be treated as free.

### Request queueing

Two waits share the `server.queue_timeout_seconds` deadline (default
300 seconds). A zero budget still allows work that can start immediately.

1. `ConcurrencyGate` controls the number of requests per model. It uses
   `capabilities.max_concurrency` or `server.default_max_concurrency`
   (zero by default, meaning unlimited). Excess requests wait in FIFO
   order. `server.max_queue_depth` defaults to 256. A full queue returns
   `503 queue_full`.
2. When a load cannot fit yet, the gateway waits for a capacity change
   and retries. It subscribes before each attempt so a release during the
   attempt wakes it up. Active requests, reserved loads and workers shutting
   down can cause temporary shortages. A permanent capacity failure
   returns immediately. A wait that times out returns `503 queue_timeout`.

A modality can declare `CONCURRENCY_CEILING`. For example, each
`decision/evaluation` model allows one active request and at most 32
queued. The smaller positive limit wins. A global zero cannot lift a
modality ceiling. Lowering the cap retires surplus permits as they become
free. Raising the cap takes effect on restart.

`queued_ms` records time spent waiting. A successful model load has its
own timing. `GET /status` includes per-model `queue_depth` even for cold
models. When no gate is bound, capabilities report `null`.

See [AI-first API design and request scheduling](SCHEDULING.md) for
how broadcast capacity wakeups (`CapacityNotifier`) and the async
`POST /v1/batches` DAG runner coordinate multi-agent workloads
across shared memory pools.

## Observability

When `telemetry.enabled` is true, the supervisor initializes the SQLite
store, recorder, sampler, VRAM tracker and log hub in `_init_telemetry`.
The gateway mounts the dashboard and data routes. See the
[endpoint inventory](TELEMETRY.md#http-endpoints) and
[settings](CONFIG.md#telemetry-observability-recorder--dashboard).

Keep the recorder importable without FastAPI or SSE dependencies.
`muse.observability.__getattr__` defers dashboard imports. The subprocess
check in `tests/observability/test_public_api.py` guards this boundary.

### Events and request traces

`muse.observability.events.EVENT_COLUMNS` defines the sparse `events`
table in `<catalog_dir>/telemetry.db`. `event_to_row` rejects unknown
fields. `TelemetryStore` adds missing nullable columns to existing
databases, so a field can be null on older records.

| Event | Source | What it measures |
| --- | --- | --- |
| `model_load` | Load director | Cold load time and memory pool |
| `model_evict` | Successful director teardown | Model, pool, size and reason |
| `request` | Gateway | Status, latency, queue, load, forward time, evicted models and observed peak VRAM |
| `sample` | Resource sampler | Free RAM and VRAM, used device memory, resident count and concurrent cold loads |

The gateway creates a `RequestTrace`. `asyncio.to_thread` carries its
`ContextVar` into the load director so a load or eviction can be attributed
to the request. A streaming request ends when its body closes. Use
`request_id` to match a trace to an `X-Muse-Request-Id` response header.

`TelemetryRecorder` queues events without blocking inference. By default
the daemon flushes batches every 0.5 seconds and the queue holds 10,000
events. A full queue drops events. Check `dropped_events` in
`GET /status` before interpreting counts. The supervisor
prunes events older than `telemetry.retention_days` on an hourly schedule.

### Reading load and device usage

- `sample.in_flight_count` counts pending cold loads. `/status` lists
  the corresponding IDs in `loading`. `active` counts request holds and
  `waiting` counts callers queued at concurrency gates. Callers waiting
  solely on capacity or a cold load are outside these counts.
- `/status` reads the resident inventory under the director lock. Pool probes
  and indexed timing lookups run outside that lock. The catalog cache holds
  only static model facts. The download at `/snapshot.sqlite` reads the WAL
  through a separate connection and includes the inventory at export time.

- The sampler records `gpu_used_gb` from total minus free device memory
  when both readings exist. `VramTracker` attributes the highest observed
  device usage during a request to `peak_vram_gb`. Concurrent requests
  can observe the same peak. Missing readings remain null.
- Idle samples default to every ten seconds. During requests the default
  is 0.25 seconds. Use the report and trace routes for request timing.
  The `latency` series returns the mean and maximum per time bucket.

### Logs and dashboard access

The supervisor's `_pump_worker_logs` tees worker output to stdout and a
`LogHub` ring buffer keyed by the first model ID at worker startup. The gateway
resolves current colocated model IDs to this key for snapshots and streams.
`telemetry.log_buffer_kb` limits buffered bytes. `subscribe_with_snapshot`
returns the buffered history and a subscription together, so new lines
arrive while a streaming client reads the history.

The HTML/CSS/JS shell is public. The data and log routes belong to the
`telemetry` auth group and are enforced by gateway admission
(`AuthAdmissionMiddleware`). With no configured token granting `telemetry`,
anonymous requests return `503 dashboard_closed`.
See [dashboard authentication](TELEMETRY.md#dashboard-authentication) and
[auth](AUTH.md).

The dashboard reads `GET /v1/telemetry/logs/{model}?limit=100` using the
same bearer header as `GET /status`. For streaming, clients can read
`GET /v1/telemetry/logs/{model}` using a bearer header covering `telemetry`.
Browser `EventSource` clients can obtain a short-lived, principal-bound
ticket via `POST /v1/telemetry/logs-ticket` and pass `?ticket=` on the SSE
connection. A ticket covers only the SSE log stream and can be reused for
reconnects until expiry (default 60 seconds) or token/account revocation.
Keep bearer tokens out of URLs.

### Eviction telemetry

`finish_eviction` records `model_evict` after teardown succeeds, including
pressure eviction, idle sweeping and admin disable. A failed disable
logs `disable_fn_raised` without recording a successful eviction.
The trace's `evicted_models` field captures evictions attributable to
that particular request under either pressure policy.

## Dead workers

After 10 unsuccessful restart attempts the monitor marks a worker dead and
the director forgets its models (`LoadDirector.forget_worker`), so the next
request cold-loads a replacement instead of getting 502s. `/health` reports
"degraded" while any worker is dead or its `failure_count` is at the 3-check
threshold, whatever its status: a crashed process is set to the threshold
but keeps status "running" through backoff, spawn and readiness wait, and a
single missed poll is not an outage. `/v1/models` lists a forgotten model as
`loaded: false`.
`supervisor.revive_worker`
(the admin restart route) gives only such a monitor-exhausted spec a fresh
budget; a spec retained dead after an unproven teardown stays dead.
A dead worker whose process could not be stopped keeps its models
accounted but blocked (503 `model_cleanup_required`) until an admin-API
disable retries the teardown or a monitor restart of that spec reaches
readiness (`LoadDirector.settle_restarted_worker`); a catalog-only disable
does not clear it.
The admin restart route (`POST /v1/admin/workers/{port}/restart`) signals a
live process, or hands a process-less spec to `revive_worker`; a refused
spec is 409 `worker_not_revivable`, and a signalled spec the helper refuses
is reported `revived: false` (re-enable or warm up the model instead).

## Fresh environment tests

A developer installation includes many optional dependencies. A model
worker has only the packages installed by its pull. The
[import audit](../tests/models/test_pip_extras_audit.py) checks direct
dependencies. The [CI smoke test](../.github/workflows/fresh-venv-smoke.yml)
checks selected models in isolated environments to catch missing
transitive dependencies.

For a local reproduction, pick an ID from the workflow's model matrix.

```bash
python scripts/smoke_fresh_venv.py --model_id dinov2-small --json
```

The smoke test can install dependencies and download model files.
For a new lightweight CPU model, add its ID to the workflow when the
runner can accommodate its dependencies and weights.

## Benchmarks

- `python -m scripts.bench.bench_residency` compares both eviction
  policies on identical CPU simulations, without installing weights.
  See the [method and results](benchmarks/2026-12-12-residency.md).
- `scripts/bench/bench_modalities.py` measures warm request latencies
  against a running server. Use `--help` for workload selection.
- `scripts/bench/bench_llm.py` measures generation throughput, time to
  first token and streaming intervals. Compare runs on the same machine
  and alternate workloads to reduce the effect of thermal throttling.

## Probe shapes

**Memory is a function of input shape, not a single number.** Whisper
at 30s audio uses different VRAM than at 5min. SDXL-Turbo at 512^2 uses
~half as much as at 1024^2. AnimateDiff at 8 frames uses roughly half
as much as at 16 frames. The `memory_gb` annotation reflects a
typical-shape peak. Probe measures the actual default shape. Future
versions may add `--shape preset=small|medium|large` sweeps to map the
full curve.
