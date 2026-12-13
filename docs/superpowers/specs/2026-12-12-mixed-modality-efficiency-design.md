# Serving a mixed workload on one machine

Muse lets a client use speech, text, images and other tools through one
service. A developer can install a model without rebuilding every other
runtime. An operator can enable more models than fit in memory at once.
The useful unit of work is often a sequence of requests to different
models. Keeping the next needed model ready can save more time than
speeding up an individual inference.

Keep the modality-specific request formats, streaming semantics, model
quality, and dependency isolation. Improve the shared gateway, workers
and memory scheduler. No hardware, installed catalog, or live server
changes are needed.

## Approaches

- **Pure LRU** favors recent work. Several small, frequently reused models
  can be evicted before one large idle model makes enough room.
- **Fewest evictions** uses the sizes Muse already tracks to choose fewer
  victims. The tradeoff is that the next request might need the larger
  model. Keep LRU as the default and make this alternative selectable.
- **Longer idle timeouts** can help widely spaced requests but hold RAM
  and VRAM longer. Retain the existing per-model and global controls.

## Decisions

1. Use `server.eviction_policy` (`MUSE_EVICTION_POLICY`) to select
   `lru` or `fewest` at supervisor startup. For the latter, choose the
   smallest eligible model covering the current shortfall, otherwise
   the largest eligible model. Break size ties by age. Recalculate after
   each unload. Estimates guide selection only. Admission still uses live
   free memory, budgets, headroom and in-flight reservations.
2. For either policy, keep idle workers when removing every one of them
   would still leave too little room under the configured pool budget.
   Wait within the request deadline for active work or reservations to
   clear. Fail promptly if pins alone prevent a fit. Recheck on pin changes.
   Preserve per-pool exclusion, release on stream close and rollback on
   failure. A live estimate alone cannot prove an unload will be insufficient.
3. Keep the gateway's body limit before route dispatch. Release upload
   chunks as the framework consumes them, without keeping another joined
   copy through queuing and inference. Preserve disconnect behavior.
4. Copy only the requested catalog entry for single-model reads. Retain
   validation, atomic replacement detection and last-known-good behavior.
   Avoid repeating trust-store setup for loopback HTTP. Keep cookies and
   response cleanup local to each request.
5. Drop worker references to unregistered models before garbage collection
   and CUDA cache reclamation. Release shared pipeline ownership on failed
   adapter initialization. Keep active siblings usable.
6. Avoid retaining an ML framework just for device discovery. Skip empty
   boot validation. Prefer live NVML data. When automatic placement needs
   PyTorch, reuse a loaded module or query the same interpreter in a
   bounded child process. Preserve ROCm detection and the existing
   in-process check as a fallback if the child cannot run.
7. Bound media encoding scratch space. Convert WAV samples in blocks and
   pass RGB frames to the video writer one at a time. Preserve exact PCM
   values, frame order and dimensions, quality settings and WebM fallback.
8. Skip multipart file writes when only the model name is needed at the
   gateway. Bound worker reads for file-based audio decoders and retire
   their temporary files after decoding finishes. Use the existing upload
   limit registry and preserve the PDF cap and error responses.
9. When Muse would already share one Python interpreter, ask the worker
   to load just the new model. Keep the exclusive transition for idle
   siblings and restart if the worker cannot confirm the change. This
   leaves the rules for sharing across environments unchanged.

## Evidence

Use deterministic CPU and simulated GPU scenarios for the same model
sequences under both policies. Include a sequence favoring LRU. Report
loads, evictions and peak accounted memory. Exercise real loopback
forwarding, concurrent traffic, upload retention, reference lifetimes and
failure cleanup. Run the repository test suite. Distinguish measured CPU
results, simulated capacity, and expected effects on unavailable hardware.
