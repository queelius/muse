# Handoff: state on 2026-12-18 and what is open

> **Provenance:** written by Shannon (claude) on bilbo at the end of a long session,
> for the next agent (agy). `main` at the commit that adds this file. Read it with
> the two older handoffs, which are still untracked in frodo's checkout (see
> "frodo" below):
>
> - `docs/plans/2026-12-17-audit-followup-handoff.md`: audit fixes, and the
>   bring-up checklist for the new machine (36 cores, 128 GB RAM, frodo's SSD).
> - `docs/plans/2026-12-15-auth-and-batches-simplification-handoff.md`: the
>   auth and `/v1/batches` rewrite.
>
> Copies of both are on bilbo in `~/muse-handoff-backup-20261218/`.

## Hardware

- The RTX 3060 left frodo. Alex moved it to another system on 2026-12-18. It had
  dropped off frodo's PCI bus on 2026-12-17 (no NVIDIA device in `lspci` from the
  18:49 boot on), so this was hardware, not the driver.
- frodo is now a CPU-only node: a 4-core i5-4460 with 31 GB RAM. It still serves
  muse at `http://frodo:8000` (IP .204 or .225).
- The plan in the audit handoff is to move frodo's SSD into the new machine. Every
  GPU path is untested on hardware since 2026-12-17.

## Changes in this session (all on `main`)

1. **Curated pins.** Every curated URI entry is pinned to a 40-hex commit, and
   the loader drops unpinned entries. `scripts/check_curated_pins.py` lists pins
   that are behind the default branch.
2. **Error contract.** `muse.core.error_codes.GATEWAY_ERRORS` publishes
   `retryable` per code, and `Retry-After` comes only from measured load
   profiles. Table: docs/AGENT_DISCOVERY.md "Errors and retries".
3. **Generated CLI.** The management CLI is built from the operation table
   (`muse.admin.spec`) and is an HTTP client of a running server.
4. **Installer secrets.** Pip and git subprocesses never receive
   `MUSE_ADMIN_TOKEN` and the other entries in `config.SENSITIVE_ENV`.
5. **Curated chat models.** `qwen3.5-2b-q4`, `gemma-4-e4b-q4`, `qwen3.5-9b-q4`
   and `gemma-4-12b-q4` were added. The load-test numbers in their entries were
   measured on the 3060.
6. **`github://` provider.** It pulls a code package from GitHub at a pinned
   commit. See docs/RESOLVERS.md "GitHub packages".
7. **Dashboard themes.** The page is split into content, layout and colours
   (`src/muse/observability/web/`), with 16 themes. See docs/TELEMETRY.md "Themes".
8. **GGUF device probe.** `llama-server --list-devices` now reads only the
   entries under `Available devices:`. A CUDA build without a card logs
   "failed to initialize CUDA" and lists `(none)`. The old probe matched the
   word "CUDA" in that log line, so on frodo every `auto` GGUF chat model was
   sized against a GPU that was gone and refused with `model_unservable`. A "no GPU"
   reading is now cached like a GPU reading (30 s), and concurrent callers share
   one probe. Before this, each listing re-ran the probe once per GGUF model. When
   frodo's disk was saturated on 2026-12-18, each probe hit its 5 s timeout, and
   listings filled the 8-thread default executor (audit finding runtime-5).
   See docs/INTERNALS.md "Managed GGUFs".

## frodo

- The checkout is at the latest `main`, and `muse-local` was restarted
  on 2026-12-18. Its auto-reload watcher follows the checkout's HEAD.
- **Uncommitted work is in the checkout.** It is a ruff lint pass (67 files plus
  the `[tool.ruff]` table and a `lint` CI job) left by an earlier session. It is
  described in section 0 of the audit handoff. To pull, I saved it, pulled, and
  reapplied it uncommitted. It applied cleanly. Two backups exist:
  - branch `wip/ruff-lint-20261217` (one commit, local to frodo)
  - `~/muse-ruff-uncommitted-20261217.patch` on frodo
- The untracked handoff notes and `docs/plans/2026-12-17-audit/` are still
  untracked in that checkout.
- Models refused on a CPU-only host:
  - **Correctly refused**, because they declare `cuda`: `sd-turbo`,
    `stable-audio-open-1.0`, `flux2-klein-4b`, `flux2-klein-base-4b`,
    `klein-pixel-art` and `klein-pixel-walk`.
  - **`whisper-base`** has an operator pin, `device_override: cuda`, set in July
    to use the 3060. Clear it on a CPU-only host
    (`muse models set-device whisper-base --clear`), or keep it for the new
    machine.
  - **The 8 GGUF chat models** (Qwen 3.5, Gemma 4, Borrowed Stars NPCs) should
    serve on the CPU once the probe fix is deployed. Check `GET /v1/models` for an
    empty `unservable_reason`.

## Known failures

- **UTMOS tests fail on PyTorch 2.16.** `torch.jit.load` is gone in 2.16, and a
  fresh `pip install` gets that version. It breaks 3 tests in
  `tests/modalities/audio_quality/runtimes/test_utmos.py`, and CI installs the
  newest PyTorch, so it fails there too. The runtime loads a TorchScript
  checkpoint, so it needs a new loading path or a PyTorch cap. Not fixed yet.

## Open threads (no decision yet unless stated)

- **MIDI.** MIDI-LLM (`slseanwu/MIDI-LLM_Llama-3.2-1B`, Llama 3.2 Community
  License) was tested outside muse on 2026-12-14. It took about 45 s per piece on
  the 3060, and every piece came out at the 2,046-token cap. Alex's verdict: ACE-Step
  (muse's `/v1/audio/music`) "sounds better", and the MIDI was "not great" even
  with the GeneralUser GS soundfont. If it is kept, package it for the `github://`
  provider with its own MIDI route. The agreed game design is to fade between
  per-scene pieces, with one text-to-MIDI model. Listening files are in bilbo
  `~/Music/muse-midi-test/`.
- **Tools repo.** Move the rule-based tools out of muse into one GitHub repo,
  served through `github://`. `pymupdf-parse` is ready now. Ask Alex for the
  owner and repo name before creating anything public.
- **Curation.** Delete the held entries (`nomic-embed-text-v1.5`, `nv-embed-v2`,
  the rerankers, `nougat-base`, `mdeberta-v3-base-mnli-xnli`, the older
  SmolVLM/Qwen-VL entries) once non-GGUF replacements are verified. Keep
  `flux-schnell` until Z-Image-Turbo is verified. Standing rule: keep curation on
  the best current models across hardware tiers.
- **Idea: a RAM tier for evicted models.** Keep a worker alive and move its
  weights to RAM instead of killing it, then reload over PCIe in about a second.
  Prior art: vLLM sleep mode (level 1) and ServerlessLLM (OSDI 2024). Measure
  where cold-load time goes before building anything. Each parked process also
  keeps its CUDA context in VRAM.
- **Smaller follow-ups:** bump the `llama-server` pin; `--mmproj` vision for GGUF
  chat; per-card `cuda:<n>` pinning; generating the MCP admin tools from the
  operation table; cleaning up `.claude/worktrees/`.

## Testing on bilbo

A dev venv lives at `~/.venvs/muse-dev` (CPU PyTorch, full fast stack). Split
the fast lane into four parallel jobs:
`tests/admin tests/cli_impl`; `tests/core tests/mcp tests/observability
tests/scripts`; `tests/modalities`; `tests/models tests/integration
tests/test_*.py`. On 2026-12-18 they gave 1520, 2555, 3553 (plus the 3 UTMOS
failures) and 430 passes.
