# CLAUDE.md

@AGENTS.md

Concise architectural invariants and non-obvious contracts for agents working in Muse. Do not duplicate reference tables here—consult the living docs under `docs/` (and [docs/HISTORY.md](docs/HISTORY.md) for archived specs/plans).

## Living Documentation Map

| Topic | Source of truth |
|---|---|
| Endpoints, quick start, CLI summary | [README.md](README.md) |
| Supervisor, workers, memory sizing, observability | [docs/INTERNALS.md](docs/INTERNALS.md) |
| Auth set-algebra, `MUSE_TOKEN`, `auth.db`, `/v1/auth/*` | [docs/AUTH.md](docs/AUTH.md) |
| Shared queue, locality, `/v1/batches` DAG runner | [docs/SCHEDULING.md](docs/SCHEDULING.md) |
| Settings registry, GPU selection, systemd | [docs/CONFIG.md](docs/CONFIG.md) |
| Modality contracts & adding a modality | [docs/MODALITIES.md](docs/MODALITIES.md) |
| Drop-in scripts & `github://` publishing | [docs/MODEL_SCRIPTS.md](docs/MODEL_SCRIPTS.md) |
| `hf://`, `file://`, `github://` resolvers & pins | [docs/RESOLVERS.md](docs/RESOLVERS.md) & [docs/HF_PLUGINS.md](docs/HF_PLUGINS.md) |
| Managed `llama-server` & chat/VLM notes | [docs/CHAT_COMPLETION.md](docs/CHAT_COMPLETION.md) |
| Discovery (`/llms.txt`, `/v1/capabilities`), error contract, MCP | [docs/AGENT_DISCOVERY.md](docs/AGENT_DISCOVERY.md) |
| Telemetry CLI, `/status`, `/snapshot.sqlite`, dashboard themes | [docs/TELEMETRY.md](docs/TELEMETRY.md) |
| Owned storage, pruning, venv/weight deduplication | [docs/STORAGE.md](docs/STORAGE.md) |
| Archived historical design specs & plans | [docs/HISTORY.md](docs/HISTORY.md) |

## Packaging & Surface Philosophy

- **PyPI vs import identity:** Distributed as **`museq`** (`pyproject.toml`), while the Python package, CLI binary (`muse`), and repo stay **`muse`**. Package data (`src/muse/curated.yaml`, speech reference voices, dashboard web assets) ships inside the wheel via `importlib.resources`.
- **Admin-only generated CLI:** Inference belongs on HTTP and MCP—never add per-modality CLI verbs (such as speech or image subcommands). Only `serve`, `mcp`, `auth` (local policy/`auth.db` tooling), and hidden `_worker` / `_probe_worker` are hand-written in `src/muse/cli.py`. Every other management command is projected 1-to-1 from `muse.admin.spec.ADMIN_OPS` and `muse.observability.spec.OBSERVABILITY_OPS` via `muse.cli_impl.http_projection` as an HTTP client of a running server (`MUSE_SERVER`, `MUSE_TOKEN`). To add a command, add an `OperationSpec` row and a handler in `src/muse/admin/manage.py`.

## Architectural Invariants

### 1. Runtime-Discovered Plugin Surfaces (No Allowlists)

Three surfaces are discovered at runtime with zero central registration lists:
1. **Modalities:** `src/muse/modalities/<name>/` (or `$MUSE_MODALITIES_DIR`, plus installed `github://` packages) exporting `MODALITY`, `build_router`, `DISCOVERY` (AST-readable literal), `PROBE_DEFAULTS`, and optional `MODEL_OPTIONAL_PATHS`.
2. **Model scripts:** `src/muse/models/<id>.py` (or `~/.muse/models/`, `$MUSE_MODELS_DIR`) exporting `MANIFEST` and `Model`. Bundled scripts win on ID collision over resolver-pulled manifests. `known_models()` keys its cache on `(catalog_key, script_dirs_key)` so newly dropped-in, edited, or removed scripts reload live without restarting `muse serve`.
3. **Resolvers & HF plugins:** `hf://`, `file://`, and `github://` in `src/muse/core/resolvers*.py`; per-modality `hf.py` exporting `HF_PLUGIN` (loaded as a standalone file—never use relative imports inside `hf.py`). Simple HF plugins use `muse.modalities._common.hf_plugin_helpers.simple_plugin(...)`.

### 2. No Cross-Modality Base Class & Strict Import Hygiene

- `ModalityRegistry` keys backends by `(modality, model_id)` and stores them as `Any`. Each modality owns its own structural `Protocol` and result dataclasses. Never introduce a shared `GenerationModel` ABC; share route/codec/upload/streaming helpers under `src/muse/modalities/_common/`.
- **Import-light core:** `muse/__init__.py`, `muse/cli.py`, `muse/core/config.py`, `muse/core/auth.py`, `muse/core/auth_db.py`, and `muse/observability/__init__.py` (PEP 562 `__getattr__`) must never pull in `torch`, `transformers`, `diffusers`, `llama_cpp`, `sentence_transformers`, or (for CLI/auth/recorder) `fastapi`. Enforced by meta-tests (`tests/observability/test_public_api.py`, `tests/core/test_no_stray_env_reads.py`).
- **Deferred ML imports & shared helpers:** Runtimes and bundled model scripts defer heavy ML imports via module-level `None` sentinels + `_ensure_deps()` and reuse `muse.core.runtime_helpers` (`select_device`, `dtype_for_name`, `set_inference_mode`, `LoadTimer`, `resolve_model_source`), enforced by `tests/core/test_runtime_helpers_meta.py`.

### 3. Auth, Admission & Batch Safety

- **Closed-by-default single credential:** `server.host` defaults to `127.0.0.1` and `auth.anonymous_scope` defaults to `none` (`∅`). Only `PUBLIC_SHELL_ENDPOINTS` (`GET /health`, `/dashboard`, `/dashboard/{asset}`, `/dashboard/themes/{theme}`, `/favicon.ico`) are unauthenticated. One universal token setting (`auth.token` / `MUSE_TOKEN`) covers CLI, `AdminClient`, `muse mcp`, dashboard, and HTTP clients.
- **Exact finite set algebra (`src/muse/core/auth.py`):** Every `ScopeExpr` evaluates to an exact `frozenset[Endpoint]` over the finite universe `U` (`discovery`, `inference`, `batches`, `telemetry`, `admin`, `auth`). Authorize once at admission (`src/muse/core/auth_middleware.py`); handlers call `require_admitted_principal(request)` and fail closed if absent.
- **Durable `0600` SQLite WAL store (`src/muse/core/auth_db.py`):** Accounts (`account_id`), minted tokens, and attenuated child tokens (`S_child = S_parent & S_requested`) persist in `<catalog_dir>/auth.db` (mode `0600` including `-wal`/`-shm`). Revocation and `disable-account` cascade transitively via recursive CTE, zero `secret_sha256`, and immediately invalidate principal-bound SSE log tickets. Never echo bearer tokens in errors, logs, or jobs.
- **Batches (`src/muse/cli_impl/batches.py`):** `/v1/batches` validates every step's `(method, path)` against the caller's principal upfront, isolates ownership by `account_id`, enforces a 64 MiB per-step output cap (`step_output_too_large`), and dispatches steps into the same gateway scheduler.

### 4. Process Model, Memory Admission & Error Contract

- **Supervisor + Gateway + Per-Model Workers:** `muse serve` runs the supervisor and in-process FastAPI gateway, starting isolated subprocess workers (`muse _worker`) inside per-model venvs (`~/.muse/venvs/<id>/`). All subprocess groups go through `muse.core.owned_process` (new session, PID==PGID validation, `WNOWAIT`/psutil leader pinning, bounded TERM->KILL teardown; enforced by `tests/core/test_child_reaping_guard.py`).
- **Catalog `enabled` vs runtime `loaded` are decoupled:** Lazy loads and evictions call `load_model_into_worker` / `unload_model_from_worker` without flipping the catalog bit; operator `enable`/`disable` flip the catalog.
- **Consistent pool resolution:** `auto` resolves to GPU VRAM iff live GPU memory is present (`memory_probe.auto_uses_cuda`), consistently across `LoadDirector`, servability checks, and sizing. `LoadDirector.acquire()` runs off the event loop (`asyncio.to_thread` + `asyncio.shield`) with cancellation-safe refcount release and per-pool in-flight reservations.
- **Off-loop inference & OOM propagation:** Route handlers offload blocking inference via `muse.modalities._common.inference.offload_call` so CUDA OOM propagates to the worker's `503 cuda_oom` handler instead of becoming a non-retryable 500. Streaming routes use `muse.modalities._common.streaming.threaded_sse_response` (never materialize `list(gen)`).
- **Wire & error contract:** Raise `ModelNotFoundError` / `error_response` (`muse.core.errors`) and register gateway error codes in `muse.core.error_codes.GATEWAY_ERRORS` (`retryable` + measured-only `Retry-After`; enforced by `tests/core/test_error_contract.py`). Audio protocols use `float32` in `[-1, 1]`; chat responses always return the catalog `model_id`, never a GGUF file path.
- **Curated & package integrity:** Every URI entry in `src/muse/curated.yaml` pins a 40-hex commit (`scripts/check_curated_pins.py` checks drift). `github://` packages hash checked-out files, reject `__pycache__`/`*.pyc`, and verify digests before load.

## Key Verification Commands

```bash
ruff check .
python scripts/preflight.py               # dep check + fast lane
pytest -m "not slow" -q                   # fast lane (CI default)
pytest tests/ -q                          # full lane (includes slow subprocess e2e)
pytest tests/test_documentation.py -q     # live docs, routes, links, CLI & config parity
```

In a worktree whose editable install points elsewhere, prefix pytest with `PYTHONPATH=src`. Use `FakeModel` and fresh `ModalityRegistry()` instances in unit tests; mark real subprocess tests `@pytest.mark.slow`.
