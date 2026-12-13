# Mixed modality efficiency implementation plan

Follow the [design](../specs/2026-12-12-mixed-modality-efficiency-design.md)
one task at a time. Keep Python 3.10 support and the existing HTTP and
plugin contracts. Use pytest with isolated catalogs. Use no live server,
installed weights, or driver changes.

## Review focus

- Model leases must outlive backend teardown, including registration failures.
- A failed adapter must leave its base available and eventually releasable.
- A CPU supervisor must still recognize a working ROCm runtime.
- Uploads must remain bounded and replayable after a client disconnect.
- Budget checks must respect reservations without making estimates into limits.
- Codecs must preserve channel order, frame order, read-only inputs and fallback.
- An in-place load must preserve busy siblings and verify the worker response.

### Task 1: Worker and pipeline ownership

- [x] In `tests/cli_impl/test_worker.py`, observe weak references during
  in-place unload for startup and later models. Verify only siblings
  survive and that failed registration closes the new backend.
- [x] Exercise failed LoRA attachment against a shared base in
  `tests/modalities/image_generation/runtimes/test_reference.py`.
- [x] Reproduce the failures, isolate backend references in short-lived
  helpers in `src/muse/cli_impl/worker.py`, and balance failed acquires in
  `src/muse/modalities/image_generation/runtimes/reference.py`.
- [x] Run both test files with `python -m pytest -q`.

### Task 2: Idle supervisor

- [x] Add tests for empty catalogs, concurrent checks, ROCm and failure
  fallback in `tests/cli_impl/test_supervisor_lazy.py` and
  `tests/core/test_memory_probe.py`. Confirm the existing eager import.
- [x] Skip unnecessary checks in `src/muse/cli_impl/supervisor.py`.
  Isolate the default CUDA runtime check in `src/muse/core/memory_probe.py`
  while retaining in-process detection for injected or loaded modules.
- [x] Run the two test files and compare fresh-process RSS and imports.

### Task 3: Gateway

- [x] Test chunk replay, disconnects and isolated HTTP clients in
  `tests/cli_impl/test_gateway.py`. Test targeted catalog reads, mutation,
  replacement and corruption in `tests/core/test_catalog.py`.
- [x] Reproduce excess copies. Change `src/muse/cli_impl/gateway.py` to
  release replay chunks on consumption and reuse only the TLS context
  for loopback clients. Add scoped reads in `src/muse/core/catalog_store.py`
  and use them in the gateway and manifest lookup.
- [x] Run `python -m pytest tests/cli_impl/test_gateway*.py tests/core/test_catalog*.py -q`.
  Measure upload allocation and concurrent loopback traffic.

### Task 4: Admission and mixed workloads

- [x] In `tests/cli_impl/test_load_director.py` exercise both pools,
  reservations, pins, changing free space and failed unloads. Verify the
  supervisor factory reads `server.eviction_policy` and defaults to `lru`.
- [x] Reproduce failures, implement the budget check and victim selection
  in `src/muse/cli_impl/load_director.py`, and wire `fewest` through
  `src/muse/core/config.py` and `src/muse/cli_impl/supervisor.py`.
- [x] Run `python -m pytest tests/cli_impl/test_load_director*.py tests/cli_impl/test_queueing*.py -q`.
- [x] Compare both policies with the same traces in
  `scripts/bench/bench_residency.py`. Document tradeoffs in
  `docs/CONFIG.md` and `docs/INTERNALS.md`.
- [x] Run `python scripts/preflight.py --check-only` and
  `python -m pytest tests/ -q`. Compare any failures to the original checkout.

### Task 5: Bounded media encoding and uploads

- [x] Test long, strided audio and per-frame RGB writes. Include WebM
  fallback after an interrupted encode.
- [x] Bound WAV conversion scratch space and process one video frame at
  a time in `src/muse/modalities/_common/`.
- [x] Avoid multipart file writes in the gateway. Bound reads for PDF,
  image and audio uploads, including copy and cancellation tests.
- [x] Run codec and route tests, compare peak allocations and verify real
  H.264 and VP9 output on synthetic inputs.
- [x] Run the full suite with the admission changes.

### Task 6: Keep same-environment models warm

- [x] Reproduce redundant backend construction through a real test worker.
- [x] Exercise authenticated in-place loading, busy siblings, failure and
  fallback in `tests/admin/test_operations.py` and `tests/admin/test_colocation.py`.
- [x] Reuse the running worker for an identical Python interpreter in
  `src/muse/admin/operations.py` under the existing worker transition.
- [x] Copy just the incoming catalog entry during worker preflight.
- [x] Run the admin and worker tests. Replay the same HTTP traffic with
  each policy and count real backend constructions and closes.
