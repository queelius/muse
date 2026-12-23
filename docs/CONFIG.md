# muse configuration

Use `muse config show` to see effective values and where they came from.
Every `muse config` command is a client of a running `muse serve`: it reads
and writes the server's file, as the server sees it.
The registry in `src/muse/core/config.py` defines the settings, environment
names, defaults and validation rules.

## Precedence

A command-line override wins when available, followed by the environment,
the YAML file and finally the built-in default. For example,
`muse serve --device cpu` overrides `MUSE_DEVICE` and `server.device`.

`muse serve` validates configuration before starting the supervisor.
`muse config set` checks a value before writing it. Ordinary `config.get`
reads can warn and fall back to a default, so a successful `show` alone
does not guarantee startup. Restart the server after changing its YAML
file or launch environment. The file is cached per process.

## Running Muse with systemd

`make config` shows the active file and the host and port resolved in
your shell. `make config HOST=127.0.0.1 PORT=9000` saves both values in
the same YAML file used by `muse config set`. Supply either value alone
to leave the other unchanged. The default `127.0.0.1` listens on loopback
only; set `0.0.0.0` explicitly for LAN access.

- `make service-install` writes and enables the systemd user unit for
  login. `make start` starts it now. If the unit is missing, the command
  prints the install step and exits.
- The unit runs `muse serve` and reads configuration at each start.
  After editing YAML, run `make restart`. Older units hardcoded the
  binding. Check `make config`, save the desired values, then run
  `make service-install` once and `make restart` to migrate.
- Installation records custom `MUSE_CONFIG` and `MUSE_CATALOG_DIR` paths.
  Other shell variables are local to your terminal. A systemd environment
  override takes precedence over YAML.
- `make start-dev` runs in the foreground without systemd. It defaults to
  loopback and the configured port. `HOST` and `PORT` overrides apply only
  to that run. With telemetry enabled, debug logs include request IDs,
  model IDs, queue time, load time and total latency.

### Choosing GPUs

Muse uses every NVIDIA GPU on the machine, in index order, unless
`server.gpus` (`MUSE_GPUS`) says otherwise. The setting lists cards as
`nvidia-smi -L` prints them, by index or UUID, in the order Muse should
prefer them: `MUSE_GPUS=1,0` or `MUSE_GPUS=GPU-5b1e...`. In
`config.yaml` a list also works: `gpus: [1, 0]`.

- A listed card that does not exist is a startup error. `muse serve`
  refuses to start and prints the cards it found: index, name, UUID and
  total memory. A malformed value is also an error, never a fallback.
- If you set `CUDA_VISIBLE_DEVICES` for Muse itself, only those cards
  exist as far as Muse is concerned. `server.gpus` then selects among
  them. Muse reads its entries as `nvidia-smi` indices or UUIDs; use UUIDs
  to avoid any numbering doubt. An empty value hides every card.
- Each card is its own memory pool. A model is loaded on exactly one card;
  Muse never splits a model across cards.
- For a GPU model, Muse takes the first listed card where the model fits
  in free memory without unloading anything. If there is none, it takes
  the first card where unloading idle models on that card makes it fit.
  If there is none, the load fails with an error that lists each card's
  shortfall. Unloading on one card never makes room on another.
- A loaded model stays on its card. A model that joins an existing shared
  worker (a LoRA and its base, the llama-server proxies, models sharing
  a virtual environment) goes to that worker's card.
- `server.gpu_budget_gb` and `server.gpu_headroom_gb` apply to each card.
- Each worker is started with `CUDA_VISIBLE_DEVICES` set to its card's
  UUID, so inside the worker that card is the only `cuda` device.
  Workers for CPU models keep Muse's environment. Models pinned to the CPU
  still hide every GPU from llama.cpp, as before.
- `muse models probe` runs as a job on the server, in the model's venv,
  and measures on the first card in `server.gpus`. Sizes are stored under
  `measurements.cuda` whatever the card. The probe uses the server's
  setting, so `MUSE_GPUS` in the client's shell has no effect.
- Operations that read GPU memory (`muse models probe`, and `muse models
  list` or `info` for models on `auto` or `cuda`) fail with the same error
  when `server.gpus` names a missing card. Commands that do not (`pull`
  without a probe, `search`, `config`) are unaffected; `muse config show`
  prints the cards the setting resolves to, or the error.
- With one card the pool is named `cuda`, as before. With several they are
  `cuda:0`, `cuda:1` and so on, numbered by position in this order.
  `GET /status`, `server.logistics.gpus` in `/v1/capabilities` and
  `/llms.txt` list each card with its index, name, UUID, total and free
  memory and the models loaded on it.
- Pinning a model to one card (`cuda:<n>` in `muse models set-device`) is
  not implemented.

Multi-card operation is tested with simulated cards only, because no
multi-card machine was available.

### Sharing the machine with other services

Muse needs no limits set to share a machine. It sizes each load against
the memory that is free at that moment, minus `server.gpu_headroom_gb` or
`server.cpu_headroom_gb`, so memory held by another service is not
available to Muse. It unloads a model that has been idle for
`server.idle_timeout_seconds`. The model's worker process ends, or
restarts without that model when it also serves others, so the memory
goes back to the system.

To hold Muse to a fixed share, three limits are available:

- `server.gpu_budget_gb` and `server.cpu_budget_gb` cap the total size of
  the models Muse keeps loaded. Muse enforces these when it admits a load,
  from each model's estimated or measured size. A model that uses more
  than its estimate can exceed the cap.
- `server.gpus` (`MUSE_GPUS`) chooses the NVIDIA cards Muse may use.
  See [Choosing GPUs](#choosing-gpus).
- CPU time and host RAM are limited by the service manager. Muse has no
  settings for them. The limits apply to the supervisor and every worker
  together, and `MemoryMax` is a hard limit: the kernel ends a process in
  the service when the total passes it.

Run `systemctl --user edit muse-local.service`, add the lines you need,
then `make restart`:

```ini
[Service]
Environment=CUDA_VISIBLE_DEVICES=0
CPUQuota=200%
MemoryMax=24G
```

`CPUQuota=200%` allows two cores' worth of CPU time. These options are
Linux and systemd only. Both need the `cpu` and `memory` controllers in
the user session, which `cat
/sys/fs/cgroup/user.slice/user-$(id -u).slice/user@$(id -u).service/cgroup.controllers`
lists.

#### Sharing a GPU with programs that post claims

Without this, Muse sees only memory that is already in use. It cannot see
that a job is about to need 8 GB, and the job cannot see that Muse's idle
models would leave if asked. With `server.gpu_claims: true`
(`MUSE_GPU_CLAIMS=1`), Muse and other programs post small files that say
what they hold and what they wait for:

- Muse posts each loaded model at its measured or estimated size. A load
  that would not fit beside the other programs waits in the normal queue
  with the retryable error `memory_busy`, which names the holder.
- Muse unloads idle models when that lets another program in: at once for
  a more urgent one, after 60 seconds without a request for the others.
  A request that is running is never stopped. When a more urgent program
  waits, the models that must leave finish their requests and take no new
  ones until there is room again.
- A process that uses CUDA without a claim counts at the memory it uses, plus
  1 GB. A desktop's memory counts where it is more than the headroom below.

The rank decides who goes first: 10 for game speech, 20 for Muse and other
services, 30 for jobs. Only CUDA cards are shared this way.

`gpu-claim` is installed with Muse and lets any program take part. It waits
for room, claims it and then becomes the command, so the claim ends when the
program does, even after a crash:

```bash
gpu-claim run --gb 6 --name train.py -- python train.py
gpu-claim run --whole-card -- ./benchmark
gpu-claim list
```

```text
0 NVIDIA GeForce RTX 3060  11.6 of 12.0 GB free  GPU-5b1e
  speech  6.5 GB  rank 10  holds for 1 s
  train.py  6.0 GB  rank 30  waits for 1 s, blocked by work that stays
```

Claim the most you expect to use. Nothing enforces it, but use above the
claim is counted. `gpu-claim run` sets `CUDA_VISIBLE_DEVICES` to the card it
was given. While it waits it can move to another card that has room.

Each card keeps 1 GB free of claims. To change that, for example on a card
that also drives a display, write `~/.config/gpu-claims.json`:

```json
{"headroom_gb": 1.0, "cards": {"GPU-5b1e...": 2.0}}
```

Restart Muse after a change. `gpu-claim` reads the file each time.

A program that holds a whole card and then asks Muse for a model on the
same card waits for itself. The request ends at
`server.queue_timeout_seconds`, but a `/v1/batches` step has no deadline.
Let such a program claim only the memory it needs.

The claims are in `$XDG_RUNTIME_DIR/gpu-claims/`, so programs share only
when they run as the same user. This has been tested with simulated cards.

## The config file

- Location: `<catalog_dir>/config.yaml`, where `catalog_dir` is
  `MUSE_CATALOG_DIR` (env) or `~/.muse`. Override the whole path with the
  `MUSE_CONFIG` env var.
- Use YAML grouped by section. For example, put `idle_timeout_seconds`
  under `server`. A missing file uses defaults.
- Bootstrap ordering: the two keys that LOCATE the file itself
  (`paths.catalog_dir`, `paths.config_file`) resolve from env+default ONLY --
  the file cannot redirect the path that finds the file. They appear in the
  generated template commented out.

## `muse config` CLI

Each command sends one request to the server's admin API (`/v1/admin/config*`),
so it needs `MUSE_SERVER` and `MUSE_TOKEN` (or a token covering `admin`) like
every management command. `--json` prints the response body unchanged.

| Command | Effect |
|---|---|
| `muse config generate [--force]` | Write a fully-commented `config.yaml` from the registry (every setting, default, env name). Every leaf is commented out at its default, so the file overrides nothing until you uncomment a group header and a leaf. Refuses to overwrite without `--force`. |
| `muse config show` | Every setting's effective value AND source (default / file / env). `auth.token` is shown as `set` or `unset`. |
| `muse config path` | Print the resolved config-file path. |
| `muse config get <key>` | Print one effective value with the same token redaction. |
| `muse config set <key> <value>` | Validate and atomically write one value into the file (preserves other keys). |
| `muse config unset <key>` | Remove one setting from the file so it falls back to env/default (prunes an empty group). The counterpart to `set`: there is no override value meaning "use the default", so reverting a key means removing it. |

Examples:

```bash
muse config generate                       # write ~/.muse/config.yaml
muse config set server.idle_timeout_seconds 0   # disable idle eviction
muse config set limits.upscale_max_input_side 2048
muse config show --json | jq '.settings[] | select(.source != "default")'
```

## Scope boundary: config.yaml vs catalog.json vs curated.yaml

- `~/.muse/config.yaml` (`muse config ...`) -- SERVER / global settings. This
  file.
- `~/.muse/catalog.json` (`muse models ...`) -- per-model, per-install state:
  the `enabled` flag, `gpu_layers_override`, `device_override` (from `muse models set-device`), probe
  `measurements`, and the persisted manifest for pulled models.
- `~/.muse/public-model-notes.json` is an optional JSON object in the catalog
  directory. Keys are model IDs and values are strings. For example,
  `{"voice-a":"The operator prefers this voice for long narration."}`
  adds an `operator_note` to discovery and diagnostics on the next read.
  These notes are public to discovery clients and have no effect on
  routing, quality tiers or eviction. The file size limit is 64 KiB.
- `src/muse/curated.yaml` (shipped package data) -- muse-blessed model
  recommendations. NOT per-deployment editable; overwritten on upgrade.

A setting can have both a global default (config.yaml) and a per-model
override (manifest capability). Idle-timeout is the canonical example:
`server.idle_timeout_seconds` is the global default;
`capabilities.idle_timeout_seconds` on a model wins for that model.

## Settings inventory

The canonical, always-current list is `muse config generate` (or
`python -c "from muse.core import config; print(config.render_template())"`).
A snapshot of the defaults:

### Server

| key | env | default |
|---|---|---|
| `server.host` | `MUSE_HOST` | `127.0.0.1` (`muse serve --host` overrides) |
| `server.port` | `MUSE_PORT` | 8000 (1–65535, `muse serve --port` overrides) |
| `server.idle_sweep_interval_seconds` | `MUSE_IDLE_SWEEP_INTERVAL_SECONDS` | 30.0 |
| `server.upload_budget_mb` | `MUSE_UPLOAD_BUDGET_MB` | 256 (MiB combined inbound body buffer) |
| `server.upload_timeout_seconds` | `MUSE_UPLOAD_TIMEOUT_SECONDS` | 60.0 (seconds to receive one body) |
| `server.idle_timeout_seconds` | `MUSE_DEFAULT_IDLE_TIMEOUT_SECONDS` | 600.0 (10 min; `<= 0` disables) |
| `server.eviction_policy` | `MUSE_EVICTION_POLICY` | `lru` (also accepts `fewest`) |
| `server.colocate_workers` | `MUSE_COLOCATE_WORKERS` | true (share compatible model families across environments) |
| `server.auto_reload_on_idle` | `MUSE_AUTO_RELOAD_ON_IDLE` | false (watch for new Git commits in editable deployments) |
| `server.auto_reload_interval_seconds` | `MUSE_AUTO_RELOAD_INTERVAL_SECONDS` | 30.0 (seconds between Git checks) |
| `server.max_request_body_mb` | `MUSE_MAX_REQUEST_BODY_MB` | 64 (MiB for the entire HTTP body) |
| `server.shutdown_grace_seconds` | `MUSE_SHUTDOWN_GRACE_SECONDS` | null |
| `server.default_max_concurrency` | `MUSE_DEFAULT_MAX_CONCURRENCY` | 0 (unlimited) |
| `server.queue_timeout_seconds` | `MUSE_QUEUE_TIMEOUT_SECONDS` | 300.0 (5 min) |
| `server.max_queue_depth` | `MUSE_MAX_QUEUE_DEPTH` | 256 (`0` opts into unbounded) |
| `server.gpu_budget_gb` | `MUSE_GPU_BUDGET_GB` | null |
| `server.cpu_budget_gb` | `MUSE_CPU_BUDGET_GB` | null |
| `server.gpu_headroom_gb` | `MUSE_GPU_HEADROOM_GB` | 1.0 |
| `server.cpu_headroom_gb` | `MUSE_CPU_HEADROOM_GB` | 2.0 |
| `server.aggregation_timeout_seconds` | `MUSE_AGGREGATION_TIMEOUT_SECONDS` | 5.0 (per-worker httpx timeout for `/v1/models` + `/health` fan-out) |
| `server.worker_ready_timeout_seconds` | `MUSE_WORKER_READY_TIMEOUT_SECONDS` | 300.0 (seconds a spawned worker may take to load and pass `/health`: lazy load, admin enable/restart and monitor restart; the director's in-flight wait is this plus 60 s) |
| `server.device` | `MUSE_DEVICE` | auto (`muse serve --device` overrides) |
| `server.gpus` | `MUSE_GPUS` | null (every NVIDIA GPU, in index order; see [Choosing GPUs](#choosing-gpus)) |
| `server.gpu_claims` | `MUSE_GPU_CLAIMS` | false (share cards with other programs; see [Sharing a GPU](#sharing-a-gpu-with-programs-that-post-claims)) |
| `server.video_cpu_offload` | `MUSE_VIDEO_CPU_OFFLOAD` | null (global override: `model`\|`sequential`\|`off`; unset uses the per-model capability) |

For an editable checkout under a process manager, `server.auto_reload_on_idle`
watches Git `HEAD`. After the commit changes and Muse becomes idle, the
supervisor exits with code 75. Configure the manager to restart it on
failure. Editing an uncommitted file does not trigger the watcher.

#### Choosing which models to unload

Keep `lru` for workloads that tend to revisit the most recently used model.
Try `fewest` when a large intermittent request would otherwise unload several
small models you use frequently.

```bash
MUSE_EVICTION_POLICY=fewest muse serve --host 127.0.0.1 --port 8000
```

The supervisor reads this setting at startup and reports it at
`server.logistics.eviction_policy` in `GET /v1/capabilities`. Both policies
respect active requests, headroom and separate RAM and VRAM budgets.
The idle timeout and emergency recovery after an out-of-memory error
operate independently. See the [workload comparison](benchmarks/2026-12-12-residency.md).

### auth

| key | env | default |
|---|---|---|
| `auth.db_path` | `MUSE_AUTH_DB` | null (-> catalog_dir/auth.db; 0600 SQLite WAL store) |
| `auth.tokens_file` | `MUSE_AUTH_TOKENS_FILE` | null (-> catalog_dir/tokens.yaml; see [AUTH.md](AUTH.md)) |
| `auth.token` | `MUSE_TOKEN` | null (set adds a universal `*` token; see [AUTH.md](AUTH.md)) |
| `auth.anonymous_scope` | `MUSE_ANONYMOUS_SCOPE` | `none` (closed-by-default; set e.g. `discovery` for public docs) |

### client

| key | env | default |
|---|---|---|
| `client.server_url` | `MUSE_SERVER` | http://localhost:8000 |

#### Access to the gateway

Muse is closed-by-default: `server.host` defaults to `127.0.0.1` and
`auth.anonymous_scope` defaults to `none` (only `/health` and the static
`/dashboard` login shell are unauthenticated). Set `MUSE_TOKEN` (or
`auth.token` in `config.yaml`) for a universal bearer token used by the
CLI, `AdminClient`, `muse mcp`, and HTTP clients, or mint scoped tokens.
Read `auth` at `GET /` or `server.auth` at `GET /v1/capabilities` to see
the effective mode (`none`, `bearer`, or `disabled`) for each surface.

### Paths

| key | env | default |
|---|---|---|
| `paths.catalog_dir` | `MUSE_CATALOG_DIR` | ~/.muse |
| `paths.home` | `MUSE_HOME` | ~/.muse |
| `paths.models_dir` | `MUSE_MODELS_DIR` | null |
| `paths.modalities_dir` | `MUSE_MODALITIES_DIR` | null |
| `paths.gguf_dir` | `MUSE_GGUF_DIR` | ~/.muse/gguf (local `file://` resolver) |
| `paths.config_file` | `MUSE_CONFIG` | null (-> catalog_dir/config.yaml) |

### Managed llama-server

| key | env | default |
|---|---|---|
| `llama_server.binary_path` | `MUSE_LLAMA_SERVER_BINARY` | null (explicit executable overrides automatic selection) |
| `llama_server.release_tag` | `MUSE_LLAMA_SERVER_RELEASE` | `b12728` |
| `llama_server.variant` | `MUSE_LLAMA_SERVER_VARIANT` | auto (also accepts `cpu`, `cuda` and `vulkan`) |
| `llama_server.startup_timeout_seconds` | `MUSE_LLAMA_SERVER_STARTUP_TIMEOUT` | 120.0 |

### Storage

| key | env | default |
|---|---|---|
| `storage.auto_prune_before_pull` | `MUSE_STORAGE_AUTO_PRUNE_BEFORE_PULL` | true |
| `storage.auto_prune_grace_hours` | `MUSE_STORAGE_AUTO_PRUNE_GRACE_HOURS` | 24 |
| `storage.auto_prune_min_free_gb` | `MUSE_STORAGE_AUTO_PRUNE_MIN_FREE_GB` | 50 |
| `storage.auto_prune_min_free_percent` | `MUSE_STORAGE_AUTO_PRUNE_MIN_FREE_PERCENT` | 5 |
| `storage.dedupe_weights` | `MUSE_STORAGE_DEDUPE_WEIGHTS` | true (hardlink identical weight blobs across Muse repositories after a pull) |
| `storage.dedupe_venvs` | `MUSE_STORAGE_DEDUPE_VENVS` | true (hardlink a pulled/refreshed venv's large package files to identical copies in other venvs) |

### install (applied by `muse pull` / `muse models refresh`)

| key | env | default |
|---|---|---|
| `install.align_torch_version` | `MUSE_INSTALL_ALIGN_TORCH_VERSION` | true (prefer a compatible Torch version already installed in a sibling environment for unpinned requirements) |
| `install.llama_cpp_wheel` | `MUSE_LLAMA_CPP_WHEEL` | null (build llama-cpp-python from source). `cu130`: prebuilt CUDA 13 wheel plus NVIDIA's pip runtime; see docs/CHAT_COMPLETION.md "GPU builds of llama-cpp-python" |

### fetch

| key | env | default |
|---|---|---|
| `fetch.allow_private` | `MUSE_ALLOW_PRIVATE_FETCH` | false (SSRF guard ON) |
| `fetch.mcp_allowed_path_prefixes` | `MUSE_MCP_ALLOWED_PATH_PREFIXES` | "" (empty = MCP cwd, unless it is `/`; a set colon-separated list replaces the cwd; `mcp.output_dir` is always readable and writable; relative entries resolve under `~` when the cwd is `/`) |

### mcp

| Key | Env | Default |
|---|---|---|
| `mcp.output_dir` | `MUSE_MCP_OUTPUT_DIR` | `./muse-output` (relative to the MCP cwd; under the home directory when the cwd is `/`) |

### limits (per-modality request caps)

| key | env | default |
|---|---|---|
| `limits.document_input_max_bytes` | `MUSE_DOCUMENT_INPUT_MAX_BYTES` | 52428800 (50 MiB per PDF) |
| `limits.document_max_pages` | `MUSE_DOCUMENT_MAX_PAGES` | 1000 |
| `limits.audio_process_max_samples` | `MUSE_AUDIO_PROCESS_MAX_SAMPLES` | 16777216 |
| `limits.audio_process_max_channels` | `MUSE_AUDIO_PROCESS_MAX_CHANNELS` | 32 |
| `limits.spritesheet_max_frames` | `MUSE_SPRITESHEET_MAX_FRAMES` | 1024 |
| `limits.image_input_max_bytes` | `MUSE_IMAGE_INPUT_MAX_BYTES` | 10485760 (10 MB) |
| `limits.image_input_max_pixels` | `MUSE_IMAGE_INPUT_MAX_PIXELS` | 16777216 (per decoded image) |
| `limits.image_input_max_total_pixels` | `MUSE_IMAGE_INPUT_MAX_TOTAL_PIXELS` | 33554432 (total decoded pixels held per request) |
| `limits.audio_cls_max_bytes` | `MUSE_AUDIO_CLS_MAX_BYTES` | 52428800 (50 MB) |
| `limits.audio_quality_max_bytes` | `MUSE_AUDIO_QUALITY_MAX_BYTES` | 52428800 (50 MB) |
| `limits.audio_quality_max_duration_seconds` | `MUSE_AUDIO_QUALITY_MAX_DURATION_SECONDS` | 600.0 |
| `limits.audio_alignment_max_bytes` | `MUSE_AUDIO_ALIGNMENT_MAX_BYTES` | 52428800 (50 MB) |
| `limits.audio_alignment_max_duration_seconds` | `MUSE_AUDIO_ALIGNMENT_MAX_DURATION_SECONDS` | 300.0 |
| `limits.audio_alignment_max_text_chars` | `MUSE_AUDIO_ALIGNMENT_MAX_TEXT_CHARS` | 50000 |
| `limits.audio_embeddings_max_bytes` | `MUSE_AUDIO_EMBEDDINGS_MAX_BYTES` | 52428800 (50 MB) |
| `limits.max_saved_voices` | `MUSE_MAX_SAVED_VOICES` | 200 |
| `limits.voice_reference_max_bytes` | `MUSE_VOICE_REFERENCE_MAX_BYTES` | 20971520 (20 MB) |
| `limits.asr_max_mb` | `MUSE_ASR_MAX_MB` | 100 |
| `limits.asr_max_duration_seconds` | `MUSE_ASR_MAX_DURATION_SECONDS` | 600.0 |
| `limits.embeddings_max_batch` | `MUSE_EMBEDDINGS_MAX_BATCH` | 2048 |
| `limits.embeddings_max_chars_per_item` | `MUSE_EMBEDDINGS_MAX_CHARS_PER_ITEM` | 100000 |
| `limits.image_embeddings_max_batch` | `MUSE_IMAGE_EMBEDDINGS_MAX_BATCH` | 64 |
| `limits.image_embeddings_decode_concurrency` | `MUSE_IMAGE_EMBEDDINGS_DECODE_CONCURRENCY` | 8 |
| `limits.image_embeddings_decode_deadline_seconds` | `MUSE_IMAGE_EMBEDDINGS_DECODE_DEADLINE_SECONDS` | 60.0 |
| `limits.segmentation_max_input_side` | `MUSE_SEGMENTATION_MAX_INPUT_SIDE` | 2048 |
| `limits.upscale_max_input_side` | `MUSE_UPSCALE_MAX_INPUT_SIDE` | 1024 |
| `limits.vectorization_max_input_side` | `MUSE_VECTORIZATION_MAX_INPUT_SIDE` | 2048 |
| `limits.pixelart_max_input_side` | `MUSE_PIXELART_MAX_INPUT_SIDE` | 4096 |
| `limits.model_3d_input_max_bytes` | `MUSE_3D_INPUT_MAX_BYTES` | 20971520 (20 MB) |
| `limits.moderations_max_batch` | `MUSE_MODERATIONS_MAX_BATCH` | 1024 |
| `limits.moderations_max_chars_per_item` | `MUSE_MODERATIONS_MAX_CHARS_PER_ITEM` | 100000 |
| `limits.classifications_max_labels` | `MUSE_CLASSIFICATIONS_MAX_LABELS` | 200 |
| `limits.rerank_max_documents` | `MUSE_RERANK_MAX_DOCUMENTS` | 1000 |
| `limits.rerank_max_query_chars` | `MUSE_RERANK_MAX_QUERY_CHARS` | 4000 |
| `limits.rerank_max_doc_chars` | `MUSE_RERANK_MAX_DOC_CHARS` | 100000 |
| `limits.summarize_max_text_chars` | `MUSE_SUMMARIZE_MAX_TEXT_CHARS` | 100000 |
| `limits.translate_max_chars` | `MUSE_TRANSLATE_MAX_CHARS` | 20000 |
| `limits.video_max_frames_b64` | `MUSE_VIDEO_MAX_FRAMES_B64` | 240 |

The gateway checks the whole body before routing. Allow room for multipart
headers, other form fields and any base64 expansion. For example, the
default 64 MiB body limit applies even on an ASR route with a 100 MiB file
limit. The worker also checks the route's own byte, pixel or duration caps.

### telemetry (observability recorder + dashboard)

| key | env | default |
|---|---|---|
| `telemetry.enabled` | `MUSE_TELEMETRY_ENABLED` | true |
| `telemetry.retention_days` | `MUSE_TELEMETRY_RETENTION_DAYS` | 7 |
| `telemetry.log_buffer_kb` | `MUSE_TELEMETRY_LOG_BUFFER_KB` | 64 |
| `telemetry.sample_interval_seconds` | `MUSE_TELEMETRY_SAMPLE_INTERVAL_SECONDS` | 10.0 |
| `telemetry.trace_sample_interval_seconds` | `MUSE_TELEMETRY_TRACE_SAMPLE_INTERVAL_SECONDS` | 0.25 |
| `telemetry.log_ticket_ttl_seconds` | `MUSE_TELEMETRY_LOG_TICKET_TTL_SECONDS` | 60.0 |

Disabling `telemetry.enabled` stops recording and sampling, skips the
worker log buffer and removes `/dashboard`, `/status`, `/snapshot.sqlite`
and `/v1/telemetry/*`. With telemetry enabled, data and log routes belong
to the `telemetry` auth group (requiring a token covering `telemetry` by
default); the HTML/CSS/JS shell is public.

`telemetry.retention_days` controls pruning of the local store. The
[SQLite download](TELEMETRY.md#offline-analysis) has shorter, fixed windows.
`telemetry.log_buffer_kb` limits buffered output per worker. Colocated
models share the buffer.

`telemetry.sample_interval_seconds` is how often the background sampler
records a `sample` event (free VRAM/RAM, loaded models, in-flight cold
loads).
`telemetry.trace_sample_interval_seconds` is the higher-cadence sampling
interval used while requests are active. It helps measure peak VRAM per request.
`telemetry.log_ticket_ttl_seconds` sets the lifetime of a ticket minted
by `POST /v1/telemetry/logs-ticket`. Browser SSE clients can use that
ticket to stream logs. The dashboard fetches buffered lines with a
normal HTTP request. See the [HTTP API](TELEMETRY.md#http-endpoints)
and the [event model](INTERNALS.md).

## Adding a new setting

Update this inventory alongside `SETTINGS` in `src/muse/core/config.py`.
`tests/test_documentation.py` compares keys, environment variables and defaults.
Read each setting at its call site with `config.get("group.key")`. A meta-test
(`tests/core/test_no_stray_env_reads.py`) fails if any code reads a `MUSE_*` env
var directly outside `muse.core.config`, so new settings must go through the
registry.
