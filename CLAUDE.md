# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

Muse serves speech, text, images, video, 3D and other models through a
shared HTTP gateway. Use the [HTTP index](README.md#http-endpoints) for the
bundled routes, `muse.core.discovery.modality_discovery()` for installed
declarations and `/v1/capabilities` for an actual server's catalog.

Per-modality wire details, runtimes, caps and history are in `docs/MODALITIES.md`
(read the modality's section before changing it). Topic docs: `docs/PIXELART.md`,
`docs/DECISIONS.md`, `docs/CHAT_COMPLETION.md`, `docs/AGENT_DISCOVERY.md`,
`docs/STORAGE.md`, `docs/CONFIG.md`, `docs/RESOLVERS.md`, `docs/HF_PLUGINS.md`,
`docs/MODEL_SCRIPTS.md`; runtime internals in `docs/INTERNALS.md`.

Modality tags are MIME-style (`audio/speech`, not `audio.speech`). The HTTP
path hierarchy mirrors the OpenAI shape where possible (`/v1/audio/speech`,
`/v1/chat/completions`, `/v1/embeddings`, `/v1/images/animations`,
`/v1/images/generations`) for client compatibility.

In addition to the per-modality routes, muse also exposes an admin
REST API under `/v1/admin/*` (v0.28.0+) for runtime model control
without restarting `muse serve`: pull, search, enable, disable, probe,
remove, config, storage, diagnostics, worker restart and job tracking.
Closed-by-default behind `MUSE_ADMIN_TOKEN` unless the direct peer is
trusted. The management CLI is generated from the same table and is a
client of a running server. See "Admin REST API" below.

The package is organized around three plugin surfaces:

- `src/muse/modalities/<mime_name>/`: self-contained wire contract
  (protocol + routes + codec). Each modality package exports
  `MODALITY: str` + `build_router: Callable[[registry], APIRouter]`.
  Discovered at runtime by `discover_modalities`.
- `src/muse/models/*.py`: flat directory of drop-in model scripts.
  Each `.py` file declares `MANIFEST: dict` + a `Model` class.
  Discovered at runtime by `discover_models`. Best for one-off models
  with custom code (NV-Embed, Bark).
- `muse.core.resolvers.*`: URI-addressable model sources. `muse pull
  hf://Qwen/Qwen3-8B-GGUF@q4_k_m` synthesizes a manifest, persists it
  in `catalog.json`, and routes requests through a generic runtime class
  (`LlamaServerModel` for GGUF chat, `SentenceTransformerModel` for ST embedders).
  Best for uniform model classes where one runtime serves many models.
  See `docs/RESOLVERS.md` and `docs/CHAT_COMPLETION.md`.

A modality-agnostic core (`muse.core`) holds the registry, discovery,
resolver dispatch, HF downloader, per-venv pip install, and FastAPI
app factory.

## Architecture

```
HTTP API (/v1/audio/speech, /v1/images/generations, /v1/images/segment, /v1/images/upscale, /v1/video/generations, /v1/models, /health)
    |
    v
muse.core.server   (FastAPI factory, mounts per-modality routers)
    |
    v
muse.core.registry (ModalityRegistry: {modality: {model_id: Model}})
    |
    v
Modality backends implementing modality-specific protocols
```

### Key modules

- `muse.core.discovery`: scans directories and returns `{model_id:
  DiscoveredModel}` (for model scripts) and `{mime_tag: build_router}`
  (for modality packages). First-found-wins on collisions; script
  errors are logged, never raised. Bundled scripts in the installed
  `muse/models/` tree get their canonical Python import name
  (`muse.models.<stem>`); external scripts get a mangled private name
  to avoid sys.modules collisions.
- `muse.core.catalog.known_models()`: discovery-driven, two-tier cache.
  The script-discovery scan (importlib) is cached for the process
  lifetime (new scripts need a restart); the merged result is memoized
  against catalog.json's file identity (path, dev, ino, size, mtime_ns,
  ctime_ns), so catalog writes from ANY
  process (admin pull subprocess, operator CLI pull/remove beside a
  running supervisor) are visible on the next call without a restart.
  Projects each script's MANIFEST onto the `CatalogEntry` shape
  the rest of muse consumes (backend_path is synthesized from the
  Model class's `__module__:__name__`). Merges two sources: discovered
  bundled scripts PLUS catalog.json entries that carry a persisted
  `manifest` field (resolver-pulled models). Bundled wins on collision.
  `pull()` dispatches by identifier shape: curated alias > `://` URI
  > bare id. `get_manifest(model_id)` prefers the persisted manifest
  for resolver-pulled models, falls back to the script module's
  MANIFEST. Catalog state lives at `~/.muse/catalog.json` (or
  `MUSE_CATALOG_DIR` env override); writes are atomic (write-then-rename).
- `muse.core.resolvers` + `muse.core.resolvers_hf`: URI -> `ResolvedModel`
  dispatch for `muse pull hf://...`. `HFResolver` sniffs each HF repo
  (`.gguf` siblings -> `chat/completion` / LlamaServerModel, whatever
  the pipeline tag; sentence-transformers tag -> `embedding/text` /
  SentenceTransformerModel). GGUF `@variant` is required; no magic
  default. It is a quant tag or an exact file name, selects model weights
  only (never `mmproj*`), and a tag matching several model files is a
  resolve error listing them. A split variant
  (`*-00001-of-0000N.gguf`) downloads every shard, records the first as
  `gguf_file` (what llama.cpp opens), and fails to resolve if a shard is
  missing from the repo (`muse.core.gguf.gguf_shard_files`). Search implemented for
  both modalities with per-variant deduping (sharded GGUFs don't emit
  one row per shard). Registers `hf://` scheme on import.
- No name guessing: HF plugins decide modality, runtime and capabilities
  only from Hub metadata (pipeline_tag, tags, files, config `model_type` /
  `architectures`, diffusers pipeline class, repo JSON via
  `hf_plugin_helpers.read_repo_json`). When nothing decides, the pull fails
  and asks for `muse pull <uri> --modality <tag>` (also the admin pull body
  `modality` and the MCP pull tool, which also take `id`, `base`,
  `revision`, `no_probe`). `--revision` takes a commit, tag or branch; the
  provider resolves it to the commit it installs. The provider contract
  (options, revisions, immutable identity) is in `Resolver` in
  `muse.core.resolvers` and docs/RESOLVERS.md "Providers". Presets only a person knows (turbo steps, distilled-model CFG)
  are written in `curated.yaml`. Exact reviewed repo-id tables (3D
  families, audio alignment, decision sources) are allowed.
- `muse.core.resolvers_github` + `muse.core.package_header` +
  `muse.core.packages`: the `github://` provider. `package_header` is the
  strict typed parser of a repository's `muse.yaml` (packages, each with one
  model and an optional modality directory). The provider reads the header
  and the modality's `__init__.py` at one commit through
  `python_sources.read_at_commit` (git objects only, no code runs), honours
  only `--revision`, and returns a manifest with a `package` block and a
  `git` receipt item. The pull checks the declared directories out with
  `install_python_sources` into the model's venv and records
  `files_sha256`; `packages.verify_installed` re-hashes before load, and
  `packages.installed_modality_roots` feeds the package modalities into
  `discovery.modality_dirs()` (memoized on the catalog file, so no restart).
  `python_sources.fetch_remote` is the one network seam tests replace.
- `muse.core.curated`: loads `src/muse/curated.yaml` (hand-edited
  recommendations list). `find_curated(id)` / `find_curated_by_uri(uri)`.
  Curated entries either alias a bundled script (`bundled: true`) or
  point at a URI; the curated id is preserved as the catalog key even
  when the URI would synthesize a different one, so newbie-friendly ids
  like `qwen3.5-4b-q4` survive end-to-end.
- `muse.core.registry.ModalityRegistry`: keyed by `(modality, model_id)`.
  First registered model per modality is the default for that modality.
  `register(modality, model, manifest=...)` stores the MANIFEST verbatim;
  `/v1/models` splats `manifest.capabilities` + top-level description
  /license/hf_repo into each entry. No shared protocol base across
  modalities.
- `muse.core.server.create_app(registry, routers)`: builds the FastAPI app
  with shared `/health` and `/v1/models`, mounts per-modality routers, and
  registers the `ModelNotFoundError` exception handler so 404s use the
  OpenAI-style `{"error":{...}}` envelope instead of FastAPI's `{"detail":...}`.
- Weightless bundled models: a bundled script may set `MANIFEST["weights"] = "none"` and omit `hf_repo` / `revision`; it must declare a positive `capabilities.memory_gb` (admission sizing has nothing on disk to measure). `muse pull` then installs the venv only, creates an empty `<catalog>/local/<model_id>` as `local_dir`, and writes a code receipt `{kind: "code", model_id, muse_version, source_sha256}` instead of a weights receipt. `/v1/models` reports `revision: null` and there is no `X-Muse-Model-Revision`; the one `code` component (`muse/<id>`) has `revision: "muse-<running version>"` in `/v1/capabilities`, and `X-Muse-Model-Artifacts` is the first 16 hex of `sha256(f"{source_sha256}:{muse.__version__}")`, so a muse upgrade that changes the library the alias script imports changes the digest. The receipt's `muse_version` is recorded but never enforced at load. Code: `catalog_pull`, `catalog`, `provenance`; tests `tests/core/test_weightless_models.py`. `pixel-tools` is the first.
- `muse.core.securefs`: the one implementation of owned-directory checks, no-follow regular-file opens, advisory locks and atomic fsynced writes; catalog, resource_registry and config call it with their own error class.
- `muse.core.owned_process`: the one implementation of owned subprocess groups (new session per child, PID==PGID validation, WNOWAIT leader pinning so a group is only signalled while its unreaped leader holds the id, never our own group, TERM-then-KILL deadlines, bounded output tails). Used by the installer runner, admin jobs and the supervisor's worker teardown and restart. Where `os.waitid` is missing (macOS on Python 3.12 and older), a leader is pinned by psutil instead: zombie status plus `ppid() == os.getpid()`, read without reaping, so it still holds its id through the final group KILL. A child that can't be pinned (no psutil, or an unvalidated group) falls back to `Popen.poll()` under its owning lock. Only owners reap: `GET /v1/admin/memory` observes with `may_reap=False`, and `tests/core/test_child_reaping_guard.py` fails on any other reaping or signalling call. macOS `killpg` returns EPERM (not ESRCH) when every group member is a zombie (XNU `killpg1` skips zombies), and `getpgid` returns ESRCH for a zombie: `signal_isolated_group(..., pinned=True)` counts ESRCH/EPERM as delivered only when a non-reaping re-observation right after the signal, under the owner's lock, shows the leader is our unreaped exited child (on Linux too, where EPERM can occur if no member accepts the signal; the guarantee stays "every member we may signal was signalled"); unpinned callers fail closed. `validated_isolated_group(..., new_session=True)` proves a pinned zombie's PGID from its `start_new_session` spawn, after a bounded (<= 80 ms) retry of the exit observation. `tests/darwin_process_semantics.py` emulates both macOS rules on Linux (`+darwin` test params; `MUSE_TEST_DARWIN_PROCESS_SEMANTICS=1` suite-wide).
- `muse.core.venv`: venv creation and `venv_transaction` (rollback-safe in-place mutation). Each `muse pull` creates `~/.muse/venvs/<model-id>/`; catalog records the `python_path`. Siblings: `pip_install` (`install_into_venv`, `pip_install_commands`), `python_sources` (pinned git sources), `owned_command` (`run_owned_command`, the installer's owned-process runner), `ports` (`find_free_port`).
- `muse.core.catalog` is the facade (enable/device/GPU-layer state, `load_backend`, provenance checks) over `catalog_store` (catalog.json I/O, schema, read cache, `_CATALOG_WRITE_LOCK`), `catalog_locks` (pull lock, storage-cache lock, resource lease), `catalog_models` (`CatalogEntry`, discovery caches, `known_models`, `get_manifest`), `catalog_pull` (`pull()` and its transactions) and `catalog_remove`. Tests patch names where they are looked up, i.e. in the submodule.
- `muse.cli_impl.worker`: single-worker mode (runs one uvicorn in one venv). Invoked via `muse _worker` (hidden subcommand).
- `muse.cli_impl.gateway`: FastAPI proxy app. Routes by `model` field in request body/query; aggregates `/v1/models` and `/health` across workers.
- `muse.cli_impl.supervisor`: orchestrates workers + gateway. `spawn_worker` + `wait_for_ready` manage subprocess lifecycle (readiness bounded by `server.worker_ready_timeout_seconds`, default 300 s, for lazy load, admin enable/restart and monitor restart); the monitor restarts crashed workers; `run_supervisor` is the entrypoint `muse serve` delegates to.
- `muse.core.opspec`: the operation table's row types (`OperationSpec`, `ParamSpec`, `RenderSpec`, `TableSpec`). `muse.admin.spec.ADMIN_OPS` and `muse.observability.spec.OBSERVABILITY_OPS` hold the rows. `muse.admin.routes` builds one FastAPI route per admin row and binds it to a plain function in `muse.admin.manage.HANDLERS`; `muse.cli_impl.http_projection` builds one typer command per row; `muse.core.auth` lists every admin row in the endpoint universe.

### Modality conventions

Each modality subpackage (`src/muse/modalities/<mime_name>/`) contains:
- `__init__.py`: exports `MODALITY: str` (MIME-style tag like `"audio/speech"`) and `build_router: Callable[[ModalityRegistry], APIRouter]`. These two are what `discover_modalities` scans for.
- `protocol.py`: Protocol + Result dataclass(es) for this modality
- `routes.py`: defines `build_router(registry) -> APIRouter`
- `codec.py`: modality-specific encoding (wav/opus for audio; png/jpeg for images; base64 float32 for embeddings; SSE+OpenAI chunk shape for chat)
- `runtimes/` (optional): *generic* runtime classes that serve many models from one implementation. `chat_completion/runtimes/llama_server.py:LlamaServerModel` serves any GGUF through a managed `llama-server`; `embedding_text/runtimes/sentence_transformers.py:SentenceTransformerModel` wraps any sentence-transformers repo. Runtime class paths are referenced by resolver-synthesized manifests.
- `audio_transcription/` was muse's first modality with multipart/form-data uploads (OpenAI Whisper wire shape). `routes.py` handles UploadFile + Form fields inline. As of v0.21.0, `image_generation/` is the second multipart consumer (`/v1/images/edits` + `/v1/images/variations`); v0.25.0 adds `image_upscale/` (`/v1/images/upscale`) as the third. Shared helpers live in `muse.modalities._common` (`uploads`: bounded upload reads, spooled temp files that are removed only after the backend returns, the fallback decode-error heuristic; `audio_decode`: TorchCodec decoding with typed errors; `audio_codec`: PCM16/WAV/Opus; `streaming`: the producer-thread SSE helper; `inference`: `run_locked`, `cap`, `check_text_batch`, `offload_call`, `result_images`, `produce_each`; `fields`: shared Form-field parsing; `video_codec`: mp4/webm/frames encoding; `gguf`: llama.cpp loading; `probe_audio`: the probe WAV; see docs/MODALITIES.md). Image inputs go through `_common/images` (typed 413/400 errors, decode off-loop); image routes run backend call plus encoding through `_common/inference.offload_call`. Routes look backends up with `registry.get_or_404(modality, model)` and read `registry.capabilities(modality, model)` (always a dict). Positive size caps read `config.get_positive(key)`.
- `text_classification/` is muse's first modality whose internal MIME tag (`text/classification`) is broader than its primary URL route (`/v1/moderations`). The wire path is OpenAI-specific; v0.35.0 added the second route `/v1/text/classifications` on the same modality tag, sharing dataclasses + protocols. Two runtimes coexist: `HFTextClassifier` (existing, for fine-tuned classifier heads) and `HFZeroShotPipeline` (v0.35.0, wraps `transformers.pipeline("zero-shot-classification")`). Capability flags `supports_classification` and `supports_zero_shot` on the manifest gate which routes / runtime calls each model accepts: a request with `candidate_labels` against a model with `supports_zero_shot=False` returns 400 `zero_shot_not_supported`; the inverse mismatch returns 400 `candidate_labels_required`, and `/v1/moderations` against a zero-shot-only model returns 400 `classification_not_supported`. The HF plugin's `_resolve` dispatches to either runtime by the `zero-shot-classification` task alone; muse never reads the repo name. See docs/MODALITIES.md for the shared text caps.

Three distinct concepts worth keeping straight:

| Surface | Who writes it | Purpose |
|---|---|---|
| `muse/models/*.py` | bundled muse + users | public model scripts, one per model, discoverable |
| `modalities/*/runtimes/*.py` | muse internal | generic runtimes, one class serves many models (GGUF, ST) |
| `muse.core.runtime_helpers` | muse internal | cross-modality utilities every runtime imports: `select_device` (cuda/mps/cpu auto-detect), `dtype_for_name` (string-to-torch.dtype map with `fp16`/`bf16`/`fp32` aliases), `set_inference_mode` (no-grad switch; literal token kept out of caller bodies via shared helper), `LoadTimer` (opt-in load-time logging context), `GGUF_DEFAULT_CONTEXT_LENGTH` (the 8192 default both the GGUF runtime and the chat resolver use). Added v0.31.0; consolidated ~30 per-runtime copies. The meta-test `tests/core/test_runtime_helpers_meta.py` AST-walks every runtime and bundled script to flag re-implementations |

Each model script (`src/muse/models/<id>.py`) contains:
- Top-level `MANIFEST: dict` with required keys `model_id`, `modality`, `hf_repo` and optional `description`, `license`, `pip_extras`, `system_packages`, `capabilities`. Anything else passes through.
- A class named exactly `Model` (tests alias it: `from muse.models.kokoro_82m import Model as KokoroModel`).
  When a generic runtime already serves the model, the script just aliases it
  (`from muse.modalities.<m>.runtimes.<x> import <Runtime> as Model`) and puts
  per-model defaults in `MANIFEST["capabilities"]`, which `load_backend`
  splats into the constructor (plus `revision`); most bundled scripts do.

Each `Model` class:
- Satisfies the modality's Protocol structurally (no base class required).
- Accepts `hf_repo=`, `local_dir=`, `device=`, `**_` in its constructor (the catalog loader calls with those kwargs; `**_` absorbs future additions).
- Prefers `local_dir` over `hf_repo` when loading weights.
- Defers heavy imports (torch, transformers, diffusers, kokoro, llama_cpp) to inside `__init__` (via an `_ensure_deps()` helper that lazy-imports into module-level sentinels). Tests patch the module-level names directly; the `_ensure_deps` check `if X is None` short-circuits when tests have pre-populated mocks. `muse --help` and `muse pull` must work without any ML deps installed.

### GGUF chat capabilities

GGUF chat runs on `llama-server` with the chat template embedded in the
GGUF (`--jinja`); muse passes no `--chat-template` and has no
template-name table. The resolver writes deterministic facts into the
persisted manifest: `supports_tools` is true when the repo's chat template
text formats tools (absent when there is no template; never from the repo
name), `supports_vision: false` (no `--mmproj` yet), `parallel_slots: 1`
and `context_length` (at most 8192). Each slot gets the full
`context_length`: `--ctx-size context_length*parallel_slots --parallel
parallel_slots`. The old keys `parallel`, `chat_format`, `chat_template`,
`no_jinja`, `cont_batching` and `cache_prompt` are a load error naming the
replacement, and a catalog entry naming the removed `LlamaCppModel` fails
at load with "remove and pull again". Request fields are forwarded to
`llama-server` unchanged or rejected with 400 (docs/CHAT_COMPLETION.md
"Request fields").

At `load_backend` time, `manifest.capabilities` is merged into the
runtime constructor's kwargs (caller kwargs win). This lets generic
runtimes like `LlamaServerModel` receive `gguf_file`, `context_length`,
`parallel_slots`, etc. without the worker layer knowing those keys
exist. The generic runtime also gets `model_id` injected, since one
class serves many models.

### Device placement precedence (v0.48.0+)

Which device a model loads on is resolved by one rule,
`muse.core.placement.effective_device` (used by `load_backend`, placement
and the supervisor's sizing; values compared lowercased), most
authoritative first:

1. **catalog `device_override`** -- an operator pin set via
   `muse models set-device <id> <auto|cpu|cuda|mps>` (clear with
   `--clear`). Stored as a top-level field on the model's catalog entry
   (NOT in the manifest), read live from `catalog.json` at load time.
   Beats everything below, so an operator can force a cpu-pinned model
   onto cuda (or pin a model to cpu to save VRAM) per deployment without
   editing the bundled script. `set-device <id> auto` un-pins to
   auto-detect.
2. **manifest `capabilities.device` pin** (model-author affinity) -- a
   value other than `"auto"` overrides the `--device` flag. Heavy
   GPU-only models declare `"cuda"`; the CPU-only models
   (`supertonic-3`, ONNX, and the weightless `pixel-tools`) declare `"cpu"`.
3. **`--device` server flag** (`muse serve --device ...`, default
   `auto`), folded into the runtime kwargs.
4. **`"auto"`** -- the runtime's `select_device` picks cuda if available,
   else mps, else cpu.

**Which GPU (`server.gpus`, env `MUSE_GPUS`).** Muse uses every NVIDIA card
in index order unless `server.gpus` lists cards (index or UUID, preference
order). An operator-set `CUDA_VISIBLE_DEVICES` limits which cards exist. A
listed card that is missing is a startup error that lists the cards found.
Each card is its own pool (`cuda` with one card, `cuda:<position>` with
several); a model loads on exactly one card. The director places a GPU load
on the first card that fits without eviction, else the first card where
evicting idle models on that card makes it fit, else fails with per-card
shortfalls. Colocated models follow their worker's card. Workers, the probe
child and `llama-server` get `CUDA_VISIBLE_DEVICES=<card uuid>`. Resolution:
`memory_probe.configured_gpus`; placement: `LoadDirector._choose_gpu_locked`.
Multi-card operation is tested with simulated cards only; per-card pinning
(`cuda:<n>`) is not implemented. See [Choosing GPUs](docs/CONFIG.md#choosing-gpus).

**Automatic placement.** Consult the individual manifest for CPU-only
models such as `pixel-tools`. A `set-device` override
takes effect on the next cold load. See [device placement](docs/INTERNALS.md#device-placement).

**`auto` resolves to a concrete memory POOL consistently across the
control plane (v0.48.0).** An `auto` model that loads on the GPU must be
*sized, admitted, and evicted* against the VRAM pool, not host RAM -- else
the LoadDirector would think it "fits" against terabytes of host RAM while
the GPU OOMs. Three sites share one resolution: `LoadDirector._resolve_pool_device` (admission and pressure eviction), `supervisor._servability_reason` (boot + request-path
capacity check), and `memory._resolve_auto_side` (the `/v1/admin/memory`
per-model breakdown, which also honors the supervisor `--device` flag
first). The sizing ladder reads an `auto` model's (and an `auto` LoRA's
base's) `measurements.<pool>` the same way (`supervisor._measurement_key`),
falling back to another device's measurement only when that pool has none,
so a catalog copied from a GPU box does not size a CPU-only host's load from
a VRAM peak. All four (director, servability, the ladder and the admin
breakdown) call one predicate, `memory_probe.auto_uses_cuda` (live NVML
reading, else the torch CUDA/ROCm detector). A probe whose inference fails
keeps an earlier, larger successful inference peak rather than replacing it
with its load-only peak. `mps` is its own case: it pools against host RAM for sizing
(pynvml is CUDA-only, and MPS is unified memory) but keeps its own `mps`
measurements bucket in `LoadDirector.observed_peak`, matching what
`muse models probe` persists. (CI cannot catch a regression here: a
CPU-only host degrades `auto` to cpu.)

GGUF chat models use the managed `llama-server` binary. Python-binding
wheels apply only to GGUF decision models.
See [GGUF placement](docs/INTERNALS.md#device-placement).

`muse models set-gpu-layers <id> <N|--all|--clear>`
pins llama.cpp `n_gpu_layers` (pin > `capabilities.n_gpu_layers` > -1; refused for non-GGUF);
`install.llama_cpp_wheel: cu130` installs CUDA llama-cpp-python wheels binary-only, and
`llama_cuda.prepare_llama_cpp()` must run before `import llama_cpp`; the chat resolver caps
`context_length` at 8192. Storage: `muse.core.venv_dedupe` hardlinks identical venv files
(`muse storage dedupe`), `muse.core.hf_seed` hardlinks shared-HF-cache blobs into
`<catalog_dir>/weights` before downloads (see `docs/STORAGE.md`). A split GGUF is accounted
against one pool only (known limitation).

### No shared supertype across modalities

`AudioResult` and `ImageResult` do NOT share a common base. Streaming semantics
differ (audio chunks are time-ordered and playable immediately; diffusion steps
are progressive refinement of one frame). A `GenerationModel` abstract base
would be a leaky abstraction. Instead, `ModalityRegistry` treats models as
`Any`, and each modality's router + codec knows its own types.

## Process model

`muse serve` is a **supervisor**, not a single process. As of v0.40.0 it
is **lazy by default**: the gateway is healthy as soon as the supervisor
boots, and per-model workers spawn on the first request that names them
(see "Lazy loading and eviction" below for the full state machine):

```
User request
    |
    v
muse serve (supervisor, port 8000)              [healthy instantly; zero workers]
  ├── gateway FastAPI app (in-process)
  │    routes by request body `model` field
  │    on cold model: director.acquire() spawns the worker
  │
  └── subprocess per loaded model (spawned lazily):
       ├── worker (port 9001, venv-kokoro)   spawned on first /v1/audio/speech
       ├── worker (port 9002, venv-sd-turbo) spawned on first /v1/images/generations
       └── (other catalog-enabled models stay unloaded until requested)
```

Each pulled model gets its own venv at `~/.muse/venvs/<model-id>/`
with exactly the pip_extras it declares. Workers run the existing
`muse.cli_impl.worker.run_worker` logic via `muse _worker`
(hidden subcommand). The supervisor brings the gateway up immediately,
runs catalog boot validation (stamps an advisory `unservable_reason` on
models that are not sizable at all or whose estimate exceeds device
capacity; the stamp is re-checked live on first request, see "Lazy loading
and eviction" below), then waits. Workers spawn on demand through
`LoadDirector.acquire`; the historical
"poll FIRST worker then promote others" boot dance is gone. Operators
who want eager loading run `muse models warmup <id>` for each model in
their startup script (see "Lazy loading and eviction" below).

The gateway extracts `model` from the request body (POST) or query
(GET), calls `director.acquire(model_id)` to ensure the worker is
loaded (cold loads pay one-shot latency; hot loads return in
sub-millisecond), forwards the request, and calls
`director.release(model_id)` on stream-close. `/v1/models` and
`/health` are aggregated across the live (loaded) workers via parallel
httpx calls; entries for catalog-enabled-but-unloaded models still
appear in `/v1/models` with `loaded: false` and the SDK can decide
whether to warm them.

This gives you dep isolation (transformers 4.46 for parler-tts
coexists with transformers 5.x for newer models), crash isolation
(a segfault in one worker does not kill the rest), and a uniform
HTTP surface (clients hit one port, do not care about internal venvs).

The supervisor also runs an auto-restart monitor thread. Every 5
seconds it polls each currently loaded worker's /health and checks for
process death through the worker's owned-process observation
(`muse.core.owned_process`, under the worker's `process_lock`, never
reaping outside the owner). After 3 consecutive failures (or
immediate process exit), the monitor terminates the existing process
and respawns it with exponential backoff (1s, 2s, 4s, ..., capped at
30s). After 10 unsuccessful restart attempts the worker is marked
dead and the director forgets its models (`LoadDirector.forget_worker`),
so the next request cold-loads a replacement instead of getting 502s;
/health reports "degraded" while any worker is dead or at the failure
threshold. Revive, retained-dead specs and the `model_cleanup_required`
block: docs/INTERNALS.md "Dead workers".
The monitor reads the dynamic loaded set from `state.director.loaded`
on each tick, so admin-driven loads and evictions show up immediately.

Use `muse models disable <id>` to mark a pulled model as inactive in
the catalog (the supervisor refuses to lazy-load it on request).
`muse models enable <id>` re-enables it and loads it. Both go through
the admin API of the running server. The `enabled` bit is catalog state;
whether a model is *actually* in memory is a separate runtime question
handled by the LoadDirector (see "Lazy loading and eviction" below).
`muse models release-idle` unloads every model with no request in flight
at once, so another program can have the GPU.

## Lazy loading and eviction

The [runtime guide](docs/INTERNALS.md#lazy-loading-and-memory-pressure)
describes sizing, admission, sharing and locking.

- `enabled` is catalog state. `loaded` reports residency. Loading and
  unloading through `LoadDirector` preserve the enabled flag.
- Pressure eviction uses `server.eviction_policy`. The default `lru`
  selects the least recently used eligible model. `fewest` prefers a
  single idle model that frees enough space. Active workers and their
  colocated models are protected. A hard budget can rule out a fit before eviction.
- The idle sweeper uses `server.idle_timeout_seconds` (default 600) unless
  `capabilities.idle_timeout_seconds` overrides it. Nonpositive values
  disable idle eviction. Warmup does not reserve memory against eviction.
- The gateway runs `acquire` off the event loop (`asyncio.to_thread` under `shield`), coalesces
  same-model cold loads on one per-model future (`_acquire_coalesced`), and reserves in-flight
  memory per pool so concurrent cold loads of different models cannot over-commit. A cancelled
  request still releases its refcount (done-callback); `_forward` cleans up on `BaseException`.
- Memory is live (pynvml / psutil minus `server.*_headroom_gb`, capped by `server.*_budget_gb`).
  A model's size comes from the four-step ladder in `supervisor._has_memory_data`:
  (1) `capabilities.memory_gb` or a probe measurement for the resolved pool, (2) for a LoRA, its
  base's estimate (never the base's weights on disk), (3) weights on disk (one GGUF variant and its shards, one
  variant per diffusers component), (4) unservable. Boot validation, the request-path re-check
  (`_servability_reason`) and `backfill_manifest_memory` share it; `auto` resolves to a pool
  through `memory_probe.auto_uses_cuda` everywhere. Observed peaks self-heal upward after solo
  loads only.
- The probe (`muse models probe`, also run by `muse pull`) is a gate on the pull: a failed load
  or inference (including degenerate image output) exits nonzero and disables the model; a
  failed probe never replaces a larger earlier inference peak.
- Request queueing (v0.55.0): per-model `capabilities.max_concurrency` (else
  `server.default_max_concurrency`, 0 = unlimited) parks requests FIFO on the loop; transient
  capacity 503s (`OperationError(retryable=True)`, e.g. `memory_busy`) wait on `CapacityNotifier` under `server.queue_timeout_seconds`
  (default 300); `server.max_queue_depth` fast-fails `queue_full`. A modality's literal
  `CONCURRENCY_CEILING` clamps every model of that modality (decision/evaluation: 1 / 32).
- Error contract: every code the request path returns is in `muse.core.error_codes.GATEWAY_ERRORS`
  with one published `retryable`; `gateway_error` / `operation_error_response` (`muse.core.errors`)
  add it, `OperationError.details` (facts) and `retry_at` (measured basis only), mirrored as
  `Retry-After`. `tests/core/test_error_contract.py` AST-checks new codes against the registry and
  the table in docs/AGENT_DISCOVERY.md "Errors and retries".

## Configuration

All server settings live in ONE declarative registry,
`muse.core.config.SETTINGS` (v0.52.0+). Each setting is one `Setting` row
(`key`, `env`, `type`, `default`, `group`, `help`); env reads, file reads,
`muse config`, and the generated template all derive from that single
list. There is no parallel lookup table. See docs/CONFIG.md for the full
settings inventory.

Resolution precedence (first wins): **CLI-override arg > `MUSE_*` env var >
`~/.muse/config.yaml` > built-in default.** The config file lives at
`<MUSE_CATALOG_DIR or ~/.muse>/config.yaml` (override the whole path with
`MUSE_CONFIG`). The two bootstrap keys (`paths.catalog_dir`,
`paths.config_file`) resolve from env+default ONLY -- the file cannot
redirect the path that locates the file. `config.get(key)` reads env LIVE
on every call and parses the file once (cached); it is LENIENT (a bad
value logs a warning and falls back to the default, never raises), so a
typo in one setting cannot 500 the request path. `muse config set` is the
STRICT path (validates and refuses a bad value).

`muse config` CLI verbs:
- `muse config generate [--force]` -- write a fully-commented `config.yaml`
  from the registry (every setting, its default, its env name; every leaf
  commented out, so it overrides nothing until edited).
- `muse config show [--json]` -- every setting's effective value AND source
  (default / file / env). `admin.token` is redacted to `set` / `unset`.
- `muse config path` -- print the resolved config-file path.
- `muse config get <key>` -- print one effective value.
- `muse config set <key> <value>` -- validate and write one value into the
  file (atomic, preserves other keys).
- `muse config unset <key>` -- remove one setting from the file so it falls
  back to env/default (the counterpart to `set`; no override value means
  "use the default", so reverting a key requires removing it).

Scope boundary: `config.yaml` is for SERVER / global settings only.
Per-model state (enable/disable, `device_override` from
`muse models set-device`, probe `measurements`) lives in
`~/.muse/catalog.json` and is edited via `muse models ...`. Shipped
recommendations live in `src/muse/curated.yaml` (package data, not
per-deployment editable). A setting can have both a global default and a
per-model override (idle-timeout is the canonical example: global
`server.idle_timeout_seconds` vs per-model
`capabilities.idle_timeout_seconds`, per-model wins).

## Admin REST API

`muse.admin` provides runtime model control under `/v1/admin/*`.
By default requests return 503 `admin_disabled` until `admin.token`
(`MUSE_ADMIN_TOKEN`) is set. Use `Authorization: Bearer <token>`.
Direct peers in explicitly trusted networks can bypass authentication.
See [access settings](docs/CONFIG.md#access-to-the-gateway).
`muse.admin.auth.check_bearer` is the one fastapi-free
bearer check; the dashboard uses it too.

Every admin route comes from one row of `muse.admin.spec.ADMIN_OPS`
(`muse.core.opspec.OperationSpec`: method, path, typed `ParamSpec`s for
path, query and body, `job`, `privilege`, `render`, `exit_code`). From each
row, `muse.admin.routes.build_admin_router` builds the FastAPI route and
binds it to the plain function of the same name in `muse.admin.manage`
(`HANDLERS`); `muse.cli_impl.http_projection` builds the CLI command;
`muse.core.auth` lists the row in the endpoint universe. Parameters are
validated from the row before any handler runs: a bad, missing or unknown
parameter is a 400 `invalid_parameter`. A job row runs its `PRECHECKS`
entry first (a bad pull option or unknown model is a 400 or 404, never a
202 job that fails later), then answers 202 `{job_id, status}`. Handlers
call Python directly and never re-enter the `muse` CLI
(`tests/admin/test_generated_routes.py::test_no_handler_reenters_the_cli`).
Only work that must run inside a model's venv is a subprocess (the probe
worker, pip installs).

Routes (the README's admin table pairs each with its CLI command):

| Endpoint | Kind | Effect |
|---|---|---|
| `GET /v1/admin/models` | sync | bundled, curated and pulled models with status and memory |
| `GET /v1/admin/models/{model_id}` | sync | catalog entry, manifest, memory and live load state |
| `DELETE /v1/admin/models/{model_id}?purge=bool` | sync | refuses 409 if loaded |
| `POST /v1/admin/models/{model_id}/enable` | job | enable and load, or join an existing load |
| `POST /v1/admin/models/{model_id}/disable` | sync | unload + catalog flip |
| `POST /v1/admin/models/{model_id}/warmup` | sync (blocks on the load) | load via the director without a refcount |
| `POST /v1/admin/models/{model_id}/device` | sync | `device_override` (`device` or `clear`) |
| `POST /v1/admin/models/{model_id}/gpu-layers` | sync | `gpu_layers_override` (`n`, `all` or `clear`) |
| `POST /v1/admin/models/probe` | job | probe `model_id`, or every enabled model when omitted |
| `POST /v1/admin/models/refresh` | job | re-install into one, `all` or `enabled` venvs |
| `POST /v1/admin/models/release-idle` | sync | unload every model with no request in flight |
| `POST /v1/admin/models/pull` | job | pull `identifier`; optional `modality`, `id`, `base`, `revision`, `no_probe` |
| `GET /v1/admin/search` | sync | resolver search |
| `GET /v1/admin/config`, `GET /v1/admin/config/path`, `GET/PUT/DELETE /v1/admin/config/{key}`, `POST /v1/admin/config/generate` | sync | the server's config.yaml |
| `GET /v1/admin/storage`, `POST /v1/admin/storage/prune`, `POST /v1/admin/storage/dedupe` | sync | storage report, prune, dedupe |
| `POST /v1/admin/doctor/resources` | sync | process registry; `repair` stops verified orphans |
| `GET /v1/admin/telemetry/db`, `GET /v1/admin/telemetry/export`, `POST /v1/admin/telemetry/prune` | sync | the telemetry store |
| `POST /v1/admin/workers/{port}/restart` | sync | SIGTERM; monitor handles bringup; revives a dead or process-less worker via `supervisor.revive_worker` (status unhealthy, restart budget reset; with a director bound, only one the monitor gave up on), else 409 `worker_not_revivable` |
| `GET /v1/admin/jobs/{job_id}` | sync | one job and its log; 404 once reaped |
| `GET /v1/admin/jobs` | sync | recent jobs newest-first |

Live read-only state (pools, workers, per-model residency and memory) is on
`GET /status`, not under `/v1/admin`.

`release-idle` reuses the idle sweeper's eviction path
(`IdleSweeper.release_idle`, a zero threshold through `_evict_candidate`).
It answers `{released: [{model_id}], skipped: [{model_id, reason}]}`;
reasons are `in_use` (requests in flight), `colocated_in_use` (shares a
worker with a busy model), `transitioning` (being disabled, evicted or
restarted) and `busy` (it changed between the snapshot and the claim).
Without a running director it is a 503 `no_director`.

State management:
- `SupervisorState` (in `muse.cli_impl.supervisor`) is a module-level
  singleton holding the live worker list, device flag, and an RLock.
  `run_supervisor` registers it on boot; admin endpoints reach it via
  `get_supervisor_state()`. The auto-restart monitor reads
  `state.workers` directly so admin mutations show up on the next tick.
- `JobStore` (in `muse.admin.jobs`) is an in-memory map of jobs with
  10-minute retention (lazy reap on every list call). A job body is a
  plain function `body(ctx, **params) -> dict` run by `run_job` in a
  daemon thread; `ctx.emit` and the thread's own INFO+ log records fill
  `log_lines` (`log_offset` counts lines dropped from the front). A
  nonzero `returncode` in the result fails the job.
  `get_default_store().shutdown()` joins the threads on gateway exit.
  Probe children never inherit `MUSE_ADMIN_TOKEN` (`config.SENSITIVE_ENV`).
- One global RLock guards SupervisorState mutations; per-model locks
  are deferred until contention becomes measurable.

Token leakage rules: the configured token is never echoed in any
error message, log line, or job record. `tests/admin/test_e2e_admin_router.py
::TestAuthEnvelope::test_token_never_appears_in_error_body` is a
regression watchdog.

Admin error envelope: auth failures use the bare OpenAI envelope
`{"error": {code, message, type}}`, matching the route-level admin errors
(which return it directly via `JSONResponse`). The auth dependency
(`verify_admin_token`) raises `HTTPException(detail={"error": ...})`,
which FastAPI's default handler would double-wrap as `{"detail":
{"error": ...}}`; `muse.admin.errors.install_admin_error_handler`
(installed by `build_gateway` right after mounting the admin router)
unwraps any HTTPException whose `detail` is already OpenAI-shaped, renders
`OperationError` from any admin route as the same envelope, and delegates to
FastAPI's default for everything else (so plain-string
details elsewhere keep their `{"detail": ...}` shape). Safe-degrading: an
includer that forgets the handler still gets a valid (if double-wrapped)
error, never a 500. `AdminClient` parses both shapes (v0.47.4).

`muse.admin.client.AdminClient` wraps the endpoints the MCP admin tools
use. `wait(job_id)` polls `/jobs/{id}` until done/failed for "fire and
block" usage. The CLI does not use it: each generated command sends its
one request itself (see "Development commands").

## Observability

The [telemetry API](docs/TELEMETRY.md#http-endpoints) exposes the read-only
`/dashboard`, live `/status`, offline `/snapshot.sqlite` and detailed
`/v1/telemetry/*` routes when enabled. The page polls status and fetches
buffered logs on demand. SSE log clients use a bearer header or a short-lived
ticket. Check `auth.telemetry` at `GET /` for the caller's access mode.

`muse.observability` records events in SQLite through a bounded queue.
Keep FastAPI imports lazy. `tests/observability/test_public_api.py` guards
this boundary. See [internals](docs/INTERNALS.md#logs-and-dashboard-access).

The page is static files in `muse/observability/web/` (`index.html` content,
`base.css` layout through colour tokens, `themes/<id>.css` colours only,
`themes.json` menu order, `app.js` behaviour), loaded by
`muse.observability.web_assets`. See [themes](docs/TELEMETRY.md#themes).

## Agent discovery

Read the [agent guide](docs/AGENT_DISCOVERY.md) for a working request.
The public discovery endpoints do not start inference workers.

- `GET /.well-known/muse.json` provides links. `GET /` negotiates JSON,
  inline Markdown or a redirect to the dashboard when available.
- `GET /llms.txt` summarizes supported operations and live memory.
  `GET /llms-full.txt` adds examples and tool names. Both guides and
  `GET /v1/capabilities` accept `?modality=` and `?model=`.
- `muse.core.capabilities` combines each package's AST-read `DISCOVERY`
  declaration with model facts and live state. `model_optional` is per
  route. `requires_any` describes model capability requirements used by
  the guides, MCP and `GET /openapi.json`. Handlers
  enforce their own checks. Keep these in sync.
- For provenance, record `X-Muse-Model` and, when present,
  `X-Muse-Model-Revision` and `X-Muse-Model-Artifacts`. Chat may also
  return `system_fingerprint`. See `muse.core.provenance`.
- A package can export `build_light_router(catalog)` beside `build_router`
  and declare `light: True`. Workers use `RegistryLightCatalog`. The
  gateway mounts `GatewayLightCatalog` ahead of the proxy. Saved-voice
  reads and metadata edits run from disk. Listing preset voices can
  forward to a worker.

## MCP server (Using muse from Claude Desktop / Claude Code)

`muse mcp` is a thin local HTTP client of a muse server. Install only the
light extra (`mcp = httpx, mcp>=1.19,<2, pillow`; the `server` extra pins the
same `mcp`):

    claude mcp add muse -e MUSE_SERVER=http://host:8000 -- uvx --from "museq[mcp]>=0.70" muse mcp

It lists `muse_describe` (the server's capabilities document), the inference
tools generated from the server's `/openapi.json` and `/v1/capabilities`
(`muse.mcp.generated`; cached 30 s), and the 10 hand-written admin tools
(`muse.mcp.tools.admin`, wrapping `/status`, `/v1/models` and `/v1/admin/*`,
gated by `MUSE_ADMIN_TOKEN` for protected operations; `muse_release_idle`
is the newest).
If the server is unreachable, only `muse_describe` and the admin tools are
listed, never stale generated tools. Tool counts are deliberately not
documented; they follow the server. The server advertises `tools.listChanged`
and sends `notifications/tools/list_changed` once per change (a model or
route added or removed, or the server coming up) to a session that has listed
tools: checked after each tool call / resource read, and every 30 s by a
stdio background watcher. HTTP mode is stateless, so it gets no push.
`model` is a plain string whose description lists compatible models, never
an `enum` (clients validate against their cached schema, so an enum would
reject a model enabled mid-session).

```
src/muse/mcp/
  server.py     MCPServer wrapping mcp.server.lowlevel.Server
  client.py     MuseClient (httpx + AdminClient delegation)
  generated.py  tools generated from the discovery document; request building and result rendering
  files.py      local file inputs (allowed prefixes) and hardened content-named outputs
  tools/admin.py   the 10 admin tools
src/muse/cli_impl/mcp_server.py  CLI entry (stdio or Streamable HTTP transport)
```

Transports: stdio (default) and `muse mcp --http --port 8088` (Starlette,
`/mcp` mount via `StreamableHTTPSessionManager`). `--filter all|admin|inference`
pins the surface. `--admin-token` / `$MUSE_ADMIN_TOKEN` supplies the admin bearer.
The HTTP transport requires this token. The bridge does not send it for
inference. A gateway requiring a distinct inference credential can be
used through the [authenticated HTTP example](docs/AGENT_DISCOVERY.md#try-a-complete-request).
Long-running ops (pull, probe, enable) return a `job_id`; poll `muse_get_jobs`.

The server sends `instructions` at initialize (`muse.mcp.server.INSTRUCTIONS`:
workflow, path-input rules, which admin tools need the token, job polling);
an admin-only or inference-only filter sends just its half. Every tool has a
`title` and `ToolAnnotations`: generated inference tools are never read-only
(any can write a file), destructive only for a DELETE route
(`muse_delete_voice`), open-world only with `*_url` / `*_urls` inputs,
idempotent on GET; `muse_remove_model`, `muse_disable_model` and
`muse_pull_model` are destructive. Generated tools support path parameters
(a required string argument per `{name}` segment, percent-encoded whole),
GET/DELETE query parameters and PATCH JSON bodies. The generated `model`
argument has `minLength: 1` and is optional on a `model_optional` route.
Full rules: docs/AGENT_DISCOVERY.md.

I/O conventions:
- Media outputs are written to files and returned as path, sha256, model and
  revision. `out_path` names the file, else a content-named file lands in
  `mcp.output_dir` (env `MUSE_MCP_OUTPUT_DIR`, default `./muse-output`).
  `preview: true` on image tools adds one inline 512 px PNG.
- A DISCOVERY route may declare `mcp_defaults` (`{argument: value}`), default arguments for its generated MCP tool (`muse.core.discovery`, `muse.mcp.generated`); an explicit user argument always wins. `muse_autotile` uses `{"response_format": "zip"}` because MCP saves outputs under content-hash names, which would break the `.tres` / `.tsx` -> `<name>_blob47.png` reference; the zip keeps the five names intact.
- A DISCOVERY route may declare `text_media_fields` (`{json path: mime}`)
  for plain-text media; vectorize's `svg` is written as a UTF-8 `.svg` file.
- Path inputs (`<name>_path`) and `out_path` are allowed under the MCP
  process cwd and `mcp.output_dir` when `fetch.mcp_allowed_path_prefixes` is
  empty. A set value REPLACES the cwd (colon-separated); `mcp.output_dir` is
  always allowed, for reads and writes, so a generated file can be passed to
  another tool. A cwd of `/` (Claude Desktop) is never an implicit prefix,
  and relative entries (a relative `mcp.output_dir`, or `.` in the setting)
  then resolve under the home directory (`~/muse-output`), never `/`. (An empty setting
  used to disable path inputs; it now means cwd plus output dir.)
- `*_url` inputs on multipart routes are fetched by the MCP process (through
  `muse.core.net_fetch`'s SSRF guard) and uploaded; `*_url` inputs on JSON
  routes pass through to the server's SSRF-guarded fetch.
- An unfiltered `muse_describe` past 20,000 chars writes the full document
  to a file and returns an inline index (per modality: summary, tools,
  model ids; per model: id, modality, license, quality_tier, summary,
  loaded). With `modality` or `model` it returns the document inline.

Behaviour changes from the old hand-written tools: `muse_classify` maps to
`/v1/text/classifications` and `/v1/moderations` is now `muse_moderate`;
`muse_decide` is validated server-side (strict parser); JSON-route `*_url`
inputs are fetched by the server, multipart ones by the MCP process (above);
base64 inputs are gone (use a path or URL).

Claude Desktop config:

```json
{
  "mcpServers": {
    "muse": {
      "command": "uvx",
      "args": ["--from", "museq[mcp]>=0.70", "muse", "mcp"],
      "env": {
        "MUSE_SERVER": "http://localhost:8000",
        "MUSE_MCP_OUTPUT_DIR": "/Users/you/muse-output",
        "MUSE_ADMIN_TOKEN": "your-admin-token-here"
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

## Development commands

Choose the commands needed for the task. Set `MODEL_ID` to a model you
manage before running the commands that change catalog state.

```bash
# Install (dev)
pip install -e ".[dev,server,audio,images]"

# Full dev stack (CPU torch) - what CI installs and what preflight expects
pip install -e ".[dev,server,audio,images,embeddings]" \
    --extra-index-url https://download.pytorch.org/whl/cpu

# Gate the fast lane on a non-drifted venv (used in the release ritual)
python scripts/preflight.py

# Fast lane: unit tests only (excludes slow e2e + integration)
pytest tests/ -q -m "not slow"

# Full lane including supervisor subprocess tests
pytest tests/ -q

# Integration tests (opt-in, hit a real muse server)
MUSE_REMOTE_SERVER=http://127.0.0.1:8000 pytest tests/integration/
# Override which chat model the integration suite targets:
MUSE_REMOTE_SERVER=http://127.0.0.1:8000 \
    MUSE_CHAT_MODEL_ID=qwen3.5-9b-q4 pytest tests/integration/

# One modality contract, or one bundled model
pytest tests/modalities/chat_completion/
pytest tests/models/test_kokoro_82m.py

# Single test by name
pytest tests/core/test_resolvers.py::test_register_and_get_resolver -v

# Coverage
pytest tests/ -m "not slow" --cov=muse

# Server first: every management command below is a client of it.
export MUSE_ADMIN_TOKEN="$(openssl rand -hex 32)"
muse serve --host 127.0.0.1 --port 8000

# In another shell with the same MUSE_ADMIN_TOKEN (and MUSE_SERVER when
# the server is not at the default URL). Commands are generated from the
# operation table; shared options: --server, --token, --timeout, --json.
muse --help                                    # top-level help (typer-styled)
muse models list                               # bundled + curated + pulled
muse models list --available --modality chat/completion
muse models list --json                        # the response body unchanged
muse search qwen3 --modality chat/completion --max-size-gb 10
muse pull qwen3.5-4b-q4                        # curated alias (a job: streams its log)
muse pull hf://unsloth/Qwen3.5-9B-GGUF@q4_k_m  # resolver URI
muse pull kokoro-82m                           # bundled bare id
muse models info "$MODEL_ID"
muse models enable "$MODEL_ID"                        # job: enable and load
muse models disable "$MODEL_ID"
muse models release-idle                       # unload every idle model now
muse models set-device "$MODEL_ID" cuda               # operator device pin (overrides manifest device)
muse models set-device "$MODEL_ID" --clear            # remove the pin
muse models remove "$MODEL_ID"
muse models refresh "$MODEL_ID"                       # re-install museq[server] + pip_extras (what pull installs)
muse models refresh --all                      # all pulled venvs, alphabetical
muse models refresh --enabled                  # only enabled venvs
muse models refresh "$MODEL_ID" --no-extras           # skip the model's pip_extras (only refresh museq[server])
muse jobs list                                 # recent jobs; `muse jobs get <id>` for one log
muse mcp                                       # MCP server for LLM clients (stdio mode)
muse mcp --http --port 8088                    # Streamable HTTP requires MUSE_ADMIN_TOKEN
muse mcp --filter admin                        # only the admin tools
muse mcp --filter inference                    # only muse_describe + generated tools

# Inference is plain HTTP (there are no per-modality Python clients).
curl -fsS http://localhost:8000/v1/audio/speech -H 'Content-Type: application/json' \
    -d '{"model": "kokoro-82m", "input": "hello"}' -o hello.wav
# OpenAI-shaped routes also work with the OpenAI SDK:
#   OpenAI(base_url="http://localhost:8000/v1", api_key="not-used")
```

Working in a git worktree: the editable install points at the main
checkout, so run tests with `PYTHONPATH=$PWD/src pytest ...` from the
worktree or you will test main's code.

Releasing (ask the owner before pushing, tagging or uploading):
1. Bump `version` in `pyproject.toml`; commit `chore(release): X.Y.Z` with a
   body summarising the release; annotated tag `vX.Y.Z` (message `vX.Y.Z`).
2. Build from a clean export, never the working tree (a stray `build/`
   dir leaks stale files into wheels): `git archive vX.Y.Z | tar -x -C
   <tmp>`, `python -m build --sdist --wheel`, `twine check`, rebuild the
   wheel from the sdist, and run `scripts/validate_installed_distribution.py`
   in a clean venv for both wheels.
3. Push `main` and the tag, wait for CI, then `twine upload` the two files
   (credentials in `~/.pypirc`). PyPI `museq` was 0.60.2 until 0.70.1;
   `uvx --from "museq[mcp]"` users get whatever PyPI has.

Commits follow Conventional Commits with a scope (`feat(pixelart): ...`,
`fix(owned-process): ...`, `docs(claude): ...`); see AGENTS.md.

## Project-specific conventions

- **Deferred imports:** `src/muse/__init__.py` and `src/muse/cli.py` MUST NOT
  import heavy libs (torch, diffusers, transformers). Each backend imports
  its heavy deps at module top-level inside a try/except so import of the
  backend module succeeds even without the deps. Tests mock at the module
  path where the library is imported. `muse --help` and `muse pull` work
  without any ML deps installed; pulling a model installs them on demand.
- **FakeModel-pattern tests:** Server and router tests use plain classes that
  satisfy the modality protocol, no real weights. Backend tests also mock
  heavy libs (see `tests/modalities/image_generation/runtimes/test_diffusers.py`).
- **No registry singleton:** each worker builds its own `ModalityRegistry()`,
  and tests create their own instances.
- **Audio is float32 in `[-1, 1]`** at the protocol boundary; codec converts
  to int16 PCM at output. Scaling uses `* 32768` + `np.clip` to reach full
  int16 range `[-32768, 32767]`.
- **Images are `Any`** at the protocol boundary; codec normalizes PIL / numpy /
  torch to PIL before encoding.
- **OpenAI error envelopes:** Use `raise ModelNotFoundError(model_id, modality)`
  from `muse.core.errors`, not `HTTPException(detail=...)`. The former gives
  `{"error":{"code","message","type"}}`; the latter gives `{"detail":...}`.
- **Streaming uses producer thread + `asyncio.Queue`**, not `list(generator)`.
  Synthesis chunks must dispatch as they're produced, not after full generation.
- **Env vars are registry settings (v0.52.0+).** Every `MUSE_*` knob is a
  row in the `muse.core.config` registry, so it can equivalently be set as
  an env var, in `~/.muse/config.yaml`, or via `muse config set`. See the
  "Configuration" section and docs/CONFIG.md for the full list. Common ones:
  `MUSE_SERVER` / `client.server_url` (client base URL), `MUSE_CATALOG_DIR`
  / `paths.catalog_dir` (catalog + config.yaml location, defaults
  `~/.muse/`), `MUSE_HOME` / `paths.home` (voices dir base),
  `MUSE_ALLOW_PRIVATE_FETCH` / `fetch.allow_private` (opt-in escape hatch
  for the SSRF guard in `muse.core.net_fetch`, which also requires http(s)
  on every redirect hop and bounds the whole fetch, excluding DNS
  resolution, by a 120 s deadline; an over-cap body is a typed
  `ResponseTooLargeError`, which image routes answer with 413;
  default off; needed only when operators on a trusted network want
  `image` URLs to reach internal services), `MUSE_IMAGE_INPUT_MAX_BYTES` / `limits.image_input_max_bytes`
  (per-request size cap for image uploads and data URLs; default 10485760 /
  10MB; read per-call so changes take effect without a server restart).
- **Auto-restart is always on.** No --no-autorestart flag in this iteration. Workers that can't stay up through 10 restart attempts are marked dead; `POST /v1/admin/workers/{port}/restart` revives one (or restart `muse serve`).
- **Enable/disable is catalog state; loaded/unloaded is runtime state (v0.40.0+).** The two are decoupled. `enabled: true` means "in service; allowed to lazy-load." `loaded` (visible via `/v1/models` and `muse models list`'s `enabled_loaded` glyph) means "currently resident on a worker." LRU eviction unloads without disabling; `muse models warmup` loads without bumping refcount. Operator-driven `muse models enable/disable` flips the catalog bit and (when the supervisor is running with `MUSE_ADMIN_TOKEN`) syncs runtime state via `enable_model` / `disable_model`; lazy-load and eviction paths use `load_model_into_worker` / `unload_model_from_worker` which skip the catalog flip.
- **The `model` field in chat responses is the catalog id**, not the GGUF filesystem path. Backends return OpenAI (or native llama-server) response dicts; the route's `codec.stamp` sets `model` to the catalog id and `system_fingerprint` to muse's provenance value (removed when muse has none) on every response and streaming chunk, and passes every other field (usage, timings) through unchanged.
- **The CLI is generated from the operation table.** `src/muse/cli.py` hand-writes only `serve`, `mcp`, `auth` (local token tooling over `tokens.yaml`) and the hidden `_worker` / `_probe_worker`. Every other command is `muse.cli_impl.http_projection.register_projected_command` applied to one `OperationSpec` row (`muse.admin.spec.ADMIN_OPS` + `muse.observability.spec.OBSERVABILITY_OPS`): a path parameter is an argument, other parameters are options unless the row marks them `positional`, and the command sends exactly one request to `client.server_url` (`MUSE_SERVER`) with `admin.token` (`MUSE_ADMIN_TOKEN`) as the bearer. A job row's command polls `GET /v1/admin/jobs/{id}`, prints new log lines, and exits with the job's status. There is no in-process fallback: an unreachable server prints the URL it tried and exits 1. One renderer reads the row's `RenderSpec` (message, fields, tables, lines; default an indented tree): a `rich` table on a TTY, plain aligned text with no ANSI and no truncation otherwise; `--json` prints the response body unchanged. To add a command, add a row and a handler in `muse.admin.manage`; never a hand-written typer function.
- **CLI exit codes propagate through `main` (v0.48.0).** Commands signal errors with `raise typer.Exit(<code>)`. `muse.cli:main` runs the app with `standalone_mode=False`, where click handles `typer.Exit` itself and *returns* the code as `app()`'s value rather than raising; `main` now returns that int (None -> 0) so the shipped `muse` binary actually exits nonzero on error. Before v0.48.0 `main` discarded the return and always exited 0; the `python -m muse.cli` subprocess tests hit `app()` in standalone mode (correct exit), so they never caught it. New `main()`-level exit-code regressions belong in `tests/cli_impl/test_set_device_cli.py`.
- **Exit codes of generated commands:** 0 success; 1 server error, unreachable server or timeout of a plain request; 2 a 4xx refusal or a bad argument; 3 a job still running at `--timeout`; 130 detached with Ctrl+C (the job keeps running); a failed job's own `returncode`; and a row's `exit_code` rule for bodies that carry an outcome (`doctor storage` exits 1 when actionable, `doctor resources` 1 unhealthy / 2 refused repair, `storage prune` 2 on failures). Tests: `tests/cli_impl/test_http_projection.py`.
- **Shared image preprocessing** (`muse.core.image_preprocessing`, v0.42.1+): four-tier dispatch ladder for image-side preprocessor selection. Public API: `read_encoder_hints(src)` (read encoder hyperparams from config.json), `DerivedImageProcessor` (synthesize a minimal preprocessor from explicit num_channels / image_size / image_mean / image_std), `build_image_processor(src, *, overrides, model_id)` (the orchestrator: override-first, then AutoImageProcessor, then encoder-hints-derived, then fail loud), and `ImageProcessorError` (structured exception pointing at the override hatch). Manifest hatch: `capabilities.image_processor_overrides: {num_channels, image_size, image_mean?, image_std?}` lets curated entries declare ground-truth preprocessing when AutoImageProcessor's sniff would be wrong (TexTeller is the canonical example: 1-channel grayscale at 448x448). Tier 3 (ViT defaults) was dropped in v0.42.1 because it produced silently wrong output for the very class of repos this fallback targets; failures now raise `ImageProcessorError` pointing at the override hatch. Currently consumed by `image_ocr`; other modalities can adopt as needed.

## Continuous integration

Two GitHub Actions workflows run on every push to `main` and every PR:

- `.github/workflows/tests.yml` runs the fast lane (`pytest -m "not slow"`)
  on Ubuntu with Python 3.10-3.14 and on macos-14 with Python 3.12 (no
  `os.waitid`, so the psutil leader-pinning path) and 3.13, with the full
  CPU stack (`pip install -e ".[dev,server,audio,images,embeddings]"`
  against the `download.pytorch.org/whl/cpu` index). A separate job is the
  wheel and sdist release gate: build both, `twine check`, rebuild the
  wheel from the sdist, and run `scripts/validate_installed_distribution.py`
  in a clean venv for each wheel. Dependencies float on latest (no
  lockfile), so an upstream breaking release surfaces here on the next push
  rather than shipping silently. Model tests are mocked, so no weights are
  downloaded.
- `.github/workflows/fresh-venv-smoke.yml` (below) validates the per-model
  fresh-venv install/load path.

Locally, run the fast lane through the preflight guard so a drifted venv
fails loudly instead of running a partial suite:

    python scripts/preflight.py            # check deps, then run the lane
    python scripts/preflight.py --check-only

## Fresh-venv smoke test (CI) and benchmarks

`.github/workflows/fresh-venv-smoke.yml` load-checks each lightweight
bundled model in a venv built as `muse pull` builds it (add new ones to its
`model:` matrix; local: `scripts/smoke_fresh_venv.py --model_id <id>`).
Benchmarks: `scripts/bench/`. Details: docs/INTERNALS.md.

## Memory accounting

Three sources of truth, in order of fidelity:

1. **`muse models probe <id>`** (most honest). Loads the model in
   isolation in its per-model venv, runs a representative inference
   (per-modality default shape from `PROBE_DEFAULTS`), captures peak
   VRAM/RAM via `torch.cuda.max_memory_allocated()` on GPU or process
   RSS on CPU. Persists per-device measurement to `~/.muse/catalog.json`
   under `measurements.<device>`. Default runs inference;
   `--no-inference` is a faster load-only mode that undersells peak.
2. **`capabilities.memory_gb` annotation** (peak-inference estimate).
   Hand-set per-model from architecture knowledge, conservative.
   Used by `muse models list` until probe measurements exist; shown
   with a `~` prefix.
3. **No data**: `-` in the list. Run probe to populate.

`muse models list` shows the number admission uses
(`supervisor.memory_estimate`): the larger of the annotation and the
measurement for the pool the model loads into (a `set-device` pin
included), tagged GPU or CPU by that pool, so an `auto` model on a
CPU-only host is CPU. The response's `enabled` block sums GPU and CPU
separately across the listed enabled models; the CLI prints it as a footer.

`muse models info <id>` shows annotation and probe measurement
side-by-side, including the inference shape that produced the peak
and the date probed, plus that admission size.

Memory depends on input shape (audio length, resolution, frames); see
docs/INTERNALS.md "Probe shapes".

Each modality declares its representative inference via a
`PROBE_DEFAULTS = {"shape": ..., "call": lambda m: ...}` dict in its
`__init__.py`. The probe subprocess gets 600 s unless the modality exports a
literal `PROBE_TIMEOUT_SECONDS` (AST-read by `discovery.probe_timeouts`; the
larger wins): video/generation declares 2700, because Wan's 2-second probe clip
under sequential CPU offload takes ~16 min including load on a 12 GB card. The probe worker imports the modality at run time and
calls the shape-default lambda against the loaded backend.

## Adding a new model (the common case)

Four paths, in order of least-to-most effort:

**1. Curated alias (easiest; a muse-blessed shortcut).** Edit
`src/muse/curated.yaml` to add a friendly id that points at an HF URI
or a bundled script. Users then `muse pull <id>` (no `hf://` prefix
needed). The curated id is preserved as the catalog key even when the
URI would synthesize a different one. See existing entries for shape.
A URI entry must pin `revision:` to a full 40-character Hub commit (the
loader drops an unpinned entry and `tests/core/test_curated_pins.py`
fails); `python scripts/check_curated_pins.py` lists pins behind the
default branch.

**2. Resolver URI (good for GGUF + sentence-transformers).** No script
needed; let the HF resolver synthesize a manifest:

```bash
muse pull hf://unsloth/Qwen3.5-9B-GGUF@q4_k_m
muse pull hf://sentence-transformers/all-MiniLM-L6-v2
```

The HF resolver sniffs the repo (`.gguf` -> chat/completion via
`LlamaServerModel`; sentence-transformers tag -> embedding/text via
`SentenceTransformerModel`), persists a synthesized manifest in
`~/.muse/catalog.json`. `muse search <query> --modality chat/completion
--max-size-gb N` helps discover candidates. See `docs/RESOLVERS.md`.

**3. Script path (for one-offs with custom code).** Models that need
non-uniform behavior (NV-Embed's custom `encode` method, Bark's
voice presets) get a hand-written script:

1. Write a `.py` file with a `MANIFEST` dict + `Model` class (see
   `docs/MODEL_SCRIPTS.md` for the full schema).
2. Drop it in `~/.muse/models/` or any dir pointed to by `$MUSE_MODELS_DIR`.
3. `muse pull <model_id>` to install deps + download weights.
4. `muse serve` picks it up.

**4. GitHub package (code that lives outside muse).** Put the model code,
and a modality package if it needs new routes, in a GitHub repository with
a `muse.yaml` header at its root. One repository can hold several
packages. `muse pull github://owner/repo/<package id> --revision <commit,
tag or branch>` reads the header at that commit without running it, checks
the declared directories out into the model's venv, records the commit and
a hash of the files, and serves the model like any other. Header schema,
checks and trust notes: `docs/RESOLVERS.md` "GitHub packages"; authoring:
`docs/MODEL_SCRIPTS.md` "Publishing a package for muse".

Bundled model scripts live in `src/muse/models/<id>.py`. Adding a
bundled model requires no catalog edits, no registry changes, and no
worker changes: discovery just finds it.

Collision precedence: bundled scripts > resolver-pulled (persisted
manifest). A resolver pull whose id names a model script is refused
outright (`ModelIdConflictError`), since the script would otherwise load
the new weights. A resolver pull whose synthesized id (the repo basename)
is already installed from a *different* repo is also refused before any
download, so `hf://alice/Foo-GGUF` and `hf://bob/Foo-GGUF` can't replace
each other; install the second with `muse pull <uri> --id <new-id>`.
Same-repo re-pulls (any case, any variant) and curated pulls, which own
their curated id, proceed as before. The check runs in
`catalog_pull._check_resolver_target`, once before and once under the model's
resource lease.

## Adding a new modality (rare)

Modalities define wire contracts; most users should NOT need to add one.
If you do:

1. Create `src/muse/modalities/<mime_name>/` (e.g. `audio_transcription/`
   for MODALITY `"audio/transcription"`). Use underscores in the dir
   name; the MIME tag has the slash.
2. Write `protocol.py` (Protocol + Result dataclass), `routes.py`
   (with `build_router(registry) -> APIRouter`) and `codec.py`
   (encoding for this modality's output).
3. Export `MODALITY = "audio/transcription"` and `build_router` from
   `__init__.py`. Re-export the protocol and result for user imports.
   Declare `DISCOVERY` and update the README route index. See
   [adding a modality](docs/MODALITIES.md#adding-a-modality).
4. (HF support) write `hf.py` exporting `HF_PLUGIN: dict` (sniff/
   resolve/search + metadata). See `docs/HF_PLUGINS.md` for the
   contract and authoring rules. Loaded via single-file import,
   so no relative imports.
5. Add bundled model scripts under `src/muse/models/` (or rely on
   the resolver alone for uniform-shape modalities).
6. Inside the new runtime / bundled script, import device + dtype
   utilities from `muse.core.runtime_helpers` rather than rolling
   your own. The four utilities (`select_device`, `dtype_for_name`,
   `set_inference_mode`, `LoadTimer`) cover the common needs and the
   meta-test (`tests/core/test_runtime_helpers_meta.py`) AST-walks
   every runtime to flag re-implementations.
7. Add tests under `tests/modalities/<mime_name>/` (route + plugin)
   and `tests/models/test_<new_model>.py`.

No edits to `worker.py`, `catalog.py`, `registry.py`, `server.py`,
or `resolvers_hf.py` are needed: discovery handles the wiring.

No gateway changes are needed either: the gateway routes by the
`model` field in the request body and forwards to whichever worker
loaded that model. New modalities are transparent to the proxy layer.

External escape hatch: dropping a modality subpackage into
`$MUSE_MODALITIES_DIR/<mime_name>/` registers it without forking muse.
Intended for experimentation, not routine extension.

Outside muse: a modality can ship in a GitHub package (`modality.path` in
its `muse.yaml`) with the same `MODALITY`, `build_router` and literal
`DISCOVERY` exports, importing itself by its directory name. A pull adds
it to discovery without a restart (unless it exports `build_light_router`);
it may not reuse a tag the bundled tree or `$MUSE_MODALITIES_DIR` has.

## Test organization

```
tests/
├── core/                 # resolvers, catalog, curated, discovery, registry, server
├── modalities/<name>/    # protocol + codec + routes + client for each modality
├── models/               # one test per bundled model script (fully mocked)
├── cli_impl/             # worker, supervisor, the generated CLI (in-process e2e marked @pytest.mark.slow)
├── integration/          # opt-in; hits a real muse server via OpenAI SDK
└── test_cli.py           # subprocess-level CLI smoke
```

Fast lane is `-m "not slow"`. `@pytest.mark.slow` marks tests that spawn
real subprocesses or supervisors (33 files, e.g.
`cli_impl/test_e2e_supervisor.py`); run the full lane before changing the
supervisor, gateway, owned-process or install paths. The real-process
suites are parametrized `waitid` / `no-waitid` (and `+darwin`, which
emulates macOS process-group rules via `tests/darwin_process_semantics.py`). The `tests/integration/` suite is separately
opt-in via `MUSE_REMOTE_SERVER` env var; fixtures auto-skip when the
server isn't reachable or the required model isn't loaded. The
`MUSE_CHAT_MODEL_ID` env var (default `qwen3.5-4b-q4`) lets the same
integration suite run against any chat model on the target server.

Test naming for integration tests:
- `test_protocol_*`: hard claims muse should always satisfy. Failure is a regression.
- `test_observe_*`: records what a particular model actually did. Usually xfail-style; useful as a watchdog (a passing xfail shows up as XPASS, signaling "upstream fixed something; promote to a hard assertion").
