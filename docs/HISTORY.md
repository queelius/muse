# Archived Historical Docs & Pruned Artifacts

Base commit anchor: `c7afe034c5b278293c6655ca04a299ab3b627cfe` (short `c7afe034`).

These historical design specs, implementation plans, notebook essays, and
v0.47.0 example/image snapshots were removed from the working tree to keep
living documentation focused. Every file remains permanently recoverable
from Git history via the `git show` command in each row.

For current architecture and contracts, see [README.md](../README.md),
[AGENTS.md](../AGENTS.md), [CLAUDE.md](../CLAUDE.md), and the living
guides in `docs/*.md`. Active session handoffs remain in `docs/plans/`.

Drift check from anchor: `git diff c7afe034..HEAD -- docs/ examples/ images-test/`.

## Historical release plans (`docs/plans/`)

Early pre-v0.30.0 implementation plans and retired design notes (active handoffs remain in `docs/plans/`).

| Recover command | Notes |
|---|---|
| `git show c7afe034:docs/plans/2026-02-13-metafunctor-tts-design.md` | Metafunctor TTS Integration Design |
| `git show c7afe034:docs/plans/2026-02-13-metafunctor-tts-implementation.md` | Metafunctor TTS Integration — Implementation Plan |
| `git show c7afe034:docs/plans/2026-02-13-narro-implementation.md` | Narro Rename and Simplification — Implementation Plan |
| `git show c7afe034:docs/plans/2026-02-13-narro-rename-design.md` | Narro: Rename and Simplification Design |
| `git show c7afe034:docs/plans/2026-02-23-hugo-integration-design.md` | Narro Hugo Integration Design |
| `git show c7afe034:docs/plans/2026-02-23-hugo-integration-implementation.md` | Hugo Integration Implementation Plan |
| `git show c7afe034:docs/plans/2026-04-13-embeddings-modality.md` | Embeddings Modality Implementation Plan |
| `git show c7afe034:docs/plans/2026-04-13-multi-venv-workers.md` | Muse Multi-Venv Workers + Gateway Implementation Plan |
| `git show c7afe034:docs/plans/2026-04-13-muse-restructure.md` | Muse Restructure: narro → muse Multi-Modality Implementation Plan |
| `git show c7afe034:docs/plans/2026-04-14-plugin-discovery-mime-modalities.md` | Plugin Discovery + MIME-Style Modalities Implementation Plan |
| `git show c7afe034:docs/plans/2026-04-14-supervisor-enhancements.md` | Supervisor Enhancements: Enable/Disable + Auto-Restart Implementation Plan |
| `git show c7afe034:docs/plans/2026-04-15-chat-completion-gguf-resolvers.md` | chat/completion + HF resolvers + GGUF Implementation Plan |
| `git show c7afe034:docs/plans/2026-11-25-borrowed-stars-npc-deployment-issue.md` | Issue / Operator Handoff: Deploy Borrowed Stars v2.1 NPC SLMs & Real-Time Voice Warmup on Muse (`192.168.0.204:8000`) |
| `git show c7afe034:docs/plans/2026-11-25-qwen3-tts-fast-inference-plan.md` | Plan: Make `qwen3-tts-0.6b-base` Fast (Sub-Real-Time Latency + Multi-Voice Micro-Batching) |
| `git show c7afe034:docs/plans/2026-11-26-qwen3-tts-streaming-batching.md` | Qwen3-TTS: streaming and batching (design, 2026-11-26) |

## Superpowers design specs (`docs/superpowers/specs/`)

Historical design specifications superseded by living docs in `docs/*.md`.

| Recover command | Notes |
|---|---|
| `git show c7afe034:docs/superpowers/specs/2026-03-16-gpu-server-quality-design.md` | Narro: GPU Server, Quality Pipeline, and Benchmark Framework |
| `git show c7afe034:docs/superpowers/specs/2026-04-22-migrate-st-embeddings-to-resolver-design.md` | I2: Migrate MiniLM + Qwen3-Embedding scripts to the resolver (design) |
| `git show c7afe034:docs/superpowers/specs/2026-04-24-audio-transcription-whisper-design.md` | audio/transcription modality (Whisper family): design |
| `git show c7afe034:docs/superpowers/specs/2026-04-25-moderations-text-classification-design.md` | /v1/moderations modality (text classification): design |
| `git show c7afe034:docs/superpowers/specs/2026-04-26-hf-resolver-plugin-refactor-design.md` | Per-modality HF resolver plugins (#129) |
| `git show c7afe034:docs/superpowers/specs/2026-04-26-image-generation-hf-plugin-design.md` | Image Generation HF Plugin + Generic Diffusers Runtime |
| `git show c7afe034:docs/superpowers/specs/2026-04-27-image-animation-modality-design.md` | `image/animation` modality (AnimateDiff and friends) |
| `git show c7afe034:docs/superpowers/specs/2026-04-27-img2img-route-extension-design.md` | Img2img extension on `/v1/images/generations` |
| `git show c7afe034:docs/superpowers/specs/2026-04-28-admin-api-design.md` | Admin REST API + `muse models info` polish (v0.28.0) |
| `git show c7afe034:docs/superpowers/specs/2026-04-28-audio-embedding-modality-design.md` | `audio/embedding` modality (CLAP / MERT audio vector embedders) |
| `git show c7afe034:docs/superpowers/specs/2026-04-28-audio-generation-modality-design.md` | `audio/generation` modality (music + SFX text-to-audio) |
| `git show c7afe034:docs/superpowers/specs/2026-04-28-image-embedding-modality-design.md` | `image/embedding` modality (CLIP / SigLIP / DINOv2 image vector embedders) |
| `git show c7afe034:docs/superpowers/specs/2026-04-28-image-segmentation-modality-design.md` | `image/segmentation` modality design |
| `git show c7afe034:docs/superpowers/specs/2026-04-28-image-upscale-modality-design.md` | `image/upscale` modality design |
| `git show c7afe034:docs/superpowers/specs/2026-04-28-images-edits-variations-design.md` | `/v1/images/edits` and `/v1/images/variations` route extensions |
| `git show c7afe034:docs/superpowers/specs/2026-04-28-muse-mcp-design.md` | muse mcp: MCP server exposing muse to LLM clients (v0.29.0) |
| `git show c7afe034:docs/superpowers/specs/2026-04-28-text-rerank-modality-design.md` | `text/rerank` modality (cross-encoder rerankers) |
| `git show c7afe034:docs/superpowers/specs/2026-04-28-text-summarization-modality-design.md` | `text/summarization` modality (BART / PEGASUS / seq2seq summarizers) |
| `git show c7afe034:docs/superpowers/specs/2026-04-28-v0.30.0-operational-polish-design.md` | v0.30.0 operational polish (#125, #110, #140) |
| `git show c7afe034:docs/superpowers/specs/2026-04-28-video-generation-modality-design.md` | `video/generation` modality design |
| `git show c7afe034:docs/superpowers/specs/2026-04-30-fresh-venv-smoke-test-design.md` | v0.32.0 fresh-venv smoke-test for CI (#124) |
| `git show c7afe034:docs/superpowers/specs/2026-04-30-runtime-consolidation-design.md` | v0.31.0 runtime helpers consolidation (#117) |
| `git show c7afe034:docs/superpowers/specs/2026-05-02-v0.34.0-operability-design.md` | v0.34.0 Operability Cleanup Design |
| `git show c7afe034:docs/superpowers/specs/2026-05-03-v0.35.0-text-classifications-design.md` | v0.35.0 Text Classifications Design |
| `git show c7afe034:docs/superpowers/specs/2026-05-04-v0.36.0-image-ocr-design.md` | v0.36.0 image/ocr Design |
| `git show c7afe034:docs/superpowers/specs/2026-05-05-v0.37.0-image-cv-design.md` | v0.37.0 image/cv Design |
| `git show c7afe034:docs/superpowers/specs/2026-05-05-v0.38.0-audio-classification-design.md` | v0.38.0 audio/classification Design |
| `git show c7afe034:docs/superpowers/specs/2026-05-05-v0.40.0-lazy-load-lru-design.md` | v0.40.0: Lazy Load + On-Demand LRU Eviction |
| `git show c7afe034:docs/superpowers/specs/2026-05-05-v0.40.1-idle-timeout-design.md` | v0.40.1: Per-Model Idle Timeout |
| `git show c7afe034:docs/superpowers/specs/2026-05-06-v0.41.0-3d-generation-design.md` | v0.41.0: 3D Generation Modality |
| `git show c7afe034:docs/superpowers/specs/2026-05-07-v0.42.0-vlm-design.md` | v0.42.0 Vision-Language Models (VLMs): Design |
| `git show c7afe034:docs/superpowers/specs/2026-05-07-v0.42.1-image-preprocessing-design.md` | v0.42.1 Cross-Modality Image Preprocessing: Design |
| `git show c7afe034:docs/superpowers/specs/2026-05-09-v0.43.0-shape-e-design.md` | v0.43.0 Shap-E Runtime + Per-Family Dispatch: Design |
| `git show c7afe034:docs/superpowers/specs/2026-05-11-v0.44.0-trellis-design.md` | v0.44.0 TRELLIS Image-to-3D: Design |
| `git show c7afe034:docs/superpowers/specs/2026-05-12-v0.45.0-hunyuan3d-design.md` | v0.45.0 Hunyuan3D-2 Dual-Direction: Design |
| `git show c7afe034:docs/superpowers/specs/2026-06-18-supertonic-tts-design.md` | Supertonic-3 TTS engine - design (v0.47.0) |
| `git show c7afe034:docs/superpowers/specs/2026-06-24-ci-test-lane-preflight-design.md` | CI test lane + preflight guard - design |
| `git show c7afe034:docs/superpowers/specs/2026-06-30-lazy-load-servability-fixes.md` | Lazy-load servability fixes (v0.47.3) |
| `git show c7afe034:docs/superpowers/specs/2026-06-30-v0.49.0-acestep-design.md` | v0.49.0 - ACE-Step text-to-music runtime |
| `git show c7afe034:docs/superpowers/specs/2026-07-02-config-hierarchy-design.md` | Config hierarchy + persistent config file (v0.52.0) |
| `git show c7afe034:docs/superpowers/specs/2026-07-02-lora-adapter-design.md` | LoRA Adapter Support for image/generation: Design |
| `git show c7afe034:docs/superpowers/specs/2026-07-03-observability-dashboard-design.md` | Observability dashboard (single-node) -- design |
| `git show c7afe034:docs/superpowers/specs/2026-07-03-video-cpu-offload-design.md` | Video CPU offload for large-pipeline T2V models (v0.52.1) |
| `git show c7afe034:docs/superpowers/specs/2026-07-04-federation-design.md` | muse federation (coordinator) -- design |
| `git show c7afe034:docs/superpowers/specs/2026-07-08-gpu-layers-pin-design.md` | GPU-Layers Operator Pin Design (`muse models set-gpu-layers`) |
| `git show c7afe034:docs/superpowers/specs/2026-07-08-optimization-pass-design.md` | Optimization Pass Design (benchmark-first; muse-vs-ollama + modality sweep) |
| `git show c7afe034:docs/superpowers/specs/2026-07-08-request-queueing-design.md` | Request Queueing Design (per-model concurrency + capacity wait) |
| `git show c7afe034:docs/superpowers/specs/2026-07-09-text-translation-design.md` | text/translation Modality Design (v0.58.0) |
| `git show c7afe034:docs/superpowers/specs/2026-10-18-decision-api-design.md` | Decision API and curated models design |
| `git show c7afe034:docs/superpowers/specs/2026-10-18-safe-model-installation-design.md` | Safe model installation design |
| `git show c7afe034:docs/superpowers/specs/2026-10-21-agent-discovery-design.md` | Agent discovery and model provenance |
| `git show c7afe034:docs/superpowers/specs/2026-10-22-local-image-models-design.md` | Local image models: design |
| `git show c7afe034:docs/superpowers/specs/2026-10-23-narration-design.md` | Narration: word timings, pronunciations, a stronger listener |
| `git show c7afe034:docs/superpowers/specs/2026-10-28-retro-pixel-assets-design.md` | Retro pixel assets: pixelize, autotiles, klein pixel LoRA |
| `git show c7afe034:docs/superpowers/specs/2026-11-20-npc-voices-design.md` | NPC voices: designed and saved voices for audio/speech |
| `git show c7afe034:docs/superpowers/specs/2026-11-24-ai-friendly-discovery-design.md` | AI-friendly discovery: voice catalog, described routes, named options |
| `git show c7afe034:docs/superpowers/specs/2026-12-12-mixed-modality-efficiency-design.md` | Serving a mixed workload on one machine |

## Superpowers implementation plans (`docs/superpowers/plans/`)

Historical release-cycle implementation plans.

| Recover command | Notes |
|---|---|
| `git show c7afe034:docs/superpowers/plans/2026-03-16-gpu-server-quality.md` | GPU Server, Quality Pipeline, and Benchmark Framework — Implementation Plan |
| `git show c7afe034:docs/superpowers/plans/2026-04-22-migrate-st-embeddings-to-resolver.md` | Migrate MiniLM + Qwen3-Embedding to resolver (Implementation Plan) |
| `git show c7afe034:docs/superpowers/plans/2026-04-24-audio-transcription-whisper.md` | audio/transcription (Whisper family) Implementation Plan |
| `git show c7afe034:docs/superpowers/plans/2026-04-25-moderations-text-classification.md` | /v1/moderations (text/classification) Implementation Plan |
| `git show c7afe034:docs/superpowers/plans/2026-04-26-hf-resolver-plugin-refactor.md` | HF Resolver Plugin Refactor Implementation Plan |
| `git show c7afe034:docs/superpowers/plans/2026-04-26-image-generation-hf-plugin.md` | Image Generation HF Plugin Implementation Plan (#141) |
| `git show c7afe034:docs/superpowers/plans/2026-04-27-image-animation-modality.md` | `image/animation` Modality Implementation Plan (#144) |
| `git show c7afe034:docs/superpowers/plans/2026-04-27-img2img-route-extension.md` | Img2img Route Extension Implementation Plan (#143) |
| `git show c7afe034:docs/superpowers/plans/2026-04-28-admin-api.md` | Implementation plan: Admin REST API + `muse models info` polish (v0.28.0) |
| `git show c7afe034:docs/superpowers/plans/2026-04-28-audio-embedding-modality.md` | `audio/embedding` Modality Implementation Plan (#146) |
| `git show c7afe034:docs/superpowers/plans/2026-04-28-audio-generation-modality.md` | `audio/generation` Modality Implementation Plan (#96) |
| `git show c7afe034:docs/superpowers/plans/2026-04-28-image-embedding-modality.md` | `image/embedding` Modality Implementation Plan (#145) |
| `git show c7afe034:docs/superpowers/plans/2026-04-28-image-segmentation-modality.md` | Implementation plan: `image/segmentation` modality (v0.26.0) |
| `git show c7afe034:docs/superpowers/plans/2026-04-28-image-upscale-modality.md` | `image/upscale` Modality Implementation Plan (#147) |
| `git show c7afe034:docs/superpowers/plans/2026-04-28-images-edits-variations.md` | `/v1/images/edits` + `/v1/images/variations` Implementation Plan (#100) |
| `git show c7afe034:docs/superpowers/plans/2026-04-28-muse-mcp.md` | Implementation plan: muse mcp (v0.29.0) |
| `git show c7afe034:docs/superpowers/plans/2026-04-28-text-rerank-modality.md` | `text/rerank` Modality Implementation Plan (#98) |
| `git show c7afe034:docs/superpowers/plans/2026-04-28-text-summarization-modality.md` | `text/summarization` Modality Implementation Plan (#104) |
| `git show c7afe034:docs/superpowers/plans/2026-04-28-v0.30.0-operational-polish.md` | Implementation plan: v0.30.0 operational polish |
| `git show c7afe034:docs/superpowers/plans/2026-04-28-video-generation-modality.md` | Implementation plan: `video/generation` modality (v0.27.0) |
| `git show c7afe034:docs/superpowers/plans/2026-04-30-fresh-venv-smoke-test.md` | v0.32.0 fresh-venv smoke-test plan (#124) |
| `git show c7afe034:docs/superpowers/plans/2026-04-30-runtime-consolidation.md` | v0.31.0 runtime helpers consolidation plan (#117) |
| `git show c7afe034:docs/superpowers/plans/2026-05-01-v0.33.0-security-correctness.md` | v0.33.0 Implementation Plan , Security + Correctness Fixes |
| `git show c7afe034:docs/superpowers/plans/2026-05-02-v0.34.0-operability.md` | v0.34.0 Implementation Plan: Operability Cleanup |
| `git show c7afe034:docs/superpowers/plans/2026-05-03-v0.35.0-text-classifications.md` | v0.35.0 Implementation Plan: text/classifications route |
| `git show c7afe034:docs/superpowers/plans/2026-05-04-v0.36.0-image-ocr.md` | v0.36.0 Implementation Plan: image/ocr |
| `git show c7afe034:docs/superpowers/plans/2026-05-05-v0.37.0-image-cv.md` | v0.37.0 Implementation Plan: image/cv |
| `git show c7afe034:docs/superpowers/plans/2026-05-05-v0.38.0-audio-classification.md` | v0.38.0 Implementation Plan: audio/classification |
| `git show c7afe034:docs/superpowers/plans/2026-05-05-v0.40.0-lazy-load-lru.md` | v0.40.0 Implementation Plan: Lazy Load + LRU Eviction |
| `git show c7afe034:docs/superpowers/plans/2026-05-05-v0.40.1-idle-timeout.md` | v0.40.1 Implementation Plan: Idle Timeout |
| `git show c7afe034:docs/superpowers/plans/2026-05-06-v0.41.0-3d-generation.md` | v0.41.0 Implementation Plan: 3D Generation Modality |
| `git show c7afe034:docs/superpowers/plans/2026-05-07-v0.42.0-vlm.md` | v0.42.0 Implementation Plan: Vision-Language Models (VLMs) |
| `git show c7afe034:docs/superpowers/plans/2026-05-07-v0.42.1-image-preprocessing.md` | v0.42.1 Implementation Plan: Cross-Modality Image Preprocessing |
| `git show c7afe034:docs/superpowers/plans/2026-05-09-v0.43.0-shape-e.md` | v0.43.0 Implementation Plan: Shap-E Runtime + Per-Family Dispatch |
| `git show c7afe034:docs/superpowers/plans/2026-05-11-v0.44.0-trellis.md` | v0.44.0 Implementation Plan: TRELLIS Image-to-3D |
| `git show c7afe034:docs/superpowers/plans/2026-05-12-v0.45.0-hunyuan3d.md` | v0.45.0 Implementation Plan: Hunyuan3D-2 Dual-Direction |
| `git show c7afe034:docs/superpowers/plans/2026-06-18-supertonic-tts.md` | Supertonic-3 TTS Engine Implementation Plan |
| `git show c7afe034:docs/superpowers/plans/2026-06-24-ci-test-lane-preflight.md` | CI test lane + preflight guard - Implementation Plan |
| `git show c7afe034:docs/superpowers/plans/2026-07-02-config-hierarchy-plan.md` | Config Hierarchy Implementation Plan |
| `git show c7afe034:docs/superpowers/plans/2026-07-02-lora-adapter-support.md` | LoRA Adapter Support Implementation Plan |
| `git show c7afe034:docs/superpowers/plans/2026-07-03-observability-dashboard.md` | Observability Dashboard Implementation Plan |
| `git show c7afe034:docs/superpowers/plans/2026-07-04-federation-coordinator.md` | Federation coordinator Implementation Plan |
| `git show c7afe034:docs/superpowers/plans/2026-07-08-gpu-layers-pin.md` | GPU-Layers Operator Pin Implementation Plan (v0.56.0) |
| `git show c7afe034:docs/superpowers/plans/2026-07-08-optimization-pass.md` | Optimization Pass Implementation Plan (v0.57.0) |
| `git show c7afe034:docs/superpowers/plans/2026-07-08-request-queueing.md` | Request Queueing Implementation Plan (v0.55.0) |
| `git show c7afe034:docs/superpowers/plans/2026-07-09-text-translation.md` | text/translation Modality Implementation Plan (v0.58.0) |
| `git show c7afe034:docs/superpowers/plans/2026-10-18-decision-api.md` | Decision API Implementation Plan |
| `git show c7afe034:docs/superpowers/plans/2026-10-18-pull-path-hardening.md` | Pull Path Hardening Implementation Plan |
| `git show c7afe034:docs/superpowers/plans/2026-10-18-safe-model-installation.md` | Safe Model Installation Implementation Plan |
| `git show c7afe034:docs/superpowers/plans/2026-10-21-agent-discovery.md` | Agent Discovery and Model Provenance Implementation Plan |
| `git show c7afe034:docs/superpowers/plans/2026-10-23-local-image-models.md` | Local Image Models Implementation Plan |
| `git show c7afe034:docs/superpowers/plans/2026-10-24-narration.md` | Narration Implementation Plan |
| `git show c7afe034:docs/superpowers/plans/2026-10-28-retro-pixel-assets.md` | Retro Pixel Assets Implementation Plan |
| `git show c7afe034:docs/superpowers/plans/2026-11-20-npc-voices.md` | NPC Voices Implementation Plan |
| `git show c7afe034:docs/superpowers/plans/2026-11-24-described-routes.md` | Described Routes (AI-friendly discovery, phase 2) Implementation Plan |
| `git show c7afe034:docs/superpowers/plans/2026-11-24-voice-catalog.md` | Voice Catalog (AI-friendly discovery, phase 1) Implementation Plan |
| `git show c7afe034:docs/superpowers/plans/2026-12-12-mixed-modality-efficiency.md` | Mixed modality efficiency implementation plan |

## Superpowers reviews & index (`docs/superpowers/`)

Historical comprehensive reviews and directory README.

| Recover command | Notes |
|---|---|
| `git show c7afe034:docs/superpowers/README.md` | docs/superpowers/ |
| `git show c7afe034:docs/superpowers/reviews/2026-07-01-full-repo-review.md` | Full-repo code review: muse (museq) @ v0.49.0 |
| `git show c7afe034:docs/superpowers/reviews/2026-07-03-comprehensive-review.md` | Muse comprehensive code review, synthesis backlog |
| `git show c7afe034:docs/superpowers/reviews/2026-12-11-hardening-review.md` | Muse hardening review |

## Design notebook essays (`docs/notebook/`)

Dec 2026 design essays; living technical specs are in `docs/SCHEDULING.md`, `docs/AUTH.md`, and `docs/AGENT_DISCOVERY.md`.

| Recover command | Notes |
|---|---|
| `git show c7afe034:docs/notebook/01-in-distribution.md` | In-Distribution Affordances and the Two 400s |
| `git show c7afe034:docs/notebook/02-profiles.md` | Don't Throw Away the Signal |
| `git show c7afe034:docs/notebook/03-locality.md` | Semantically Dumb, Physically Smart |
| `git show c7afe034:docs/notebook/04-algebra.md` | Compression as Architecture: A Finite Boolean Token Algebra |
| `git show c7afe034:docs/notebook/README.md` | The Muse Notebook |

## Pruned example snapshots & tracked test images (`examples/`, `images-test/`)

v0.47.0 captured modality outputs, driver, concurrent snapshot logs, and tracked PNGs (live examples remain in `examples/billing_gateway/`, `examples/decisions.py`, and `examples/concurrent/stress_test.py`).

| Recover command | Notes |
|---|---|
| `git show c7afe034:examples/.gitignore` | artifact |
| `git show c7afe034:examples/INDEX.md` | muse exercise - run summary |
| `git show c7afe034:examples/README.md` | muse example catalog |
| `git show c7afe034:examples/_driver.py` | py |
| `git show c7afe034:examples/audio_speech/kokoro-82m_hello.wav` | wav |
| `git show c7afe034:examples/audio_speech/metadata.json` | json |
| `git show c7afe034:examples/audio_transcription/metadata.json` | json |
| `git show c7afe034:examples/audio_transcription/transcript.json` | json |
| `git show c7afe034:examples/audio_transcription/transcript.txt` | txt |
| `git show c7afe034:examples/chat_completion/metadata.json` | json |
| `git show c7afe034:examples/chat_completion/response.json` | json |
| `git show c7afe034:examples/chat_completion/response.txt` | txt |
| `git show c7afe034:examples/concurrent/.gitignore` | artifact |
| `git show c7afe034:examples/concurrent/RESULTS.md` | Concurrency stress test: results and findings |
| `git show c7afe034:examples/concurrent/loaded_snapshots.json` | json |
| `git show c7afe034:examples/concurrent/results.json` | json |
| `git show c7afe034:examples/embedding_text/embeddings.json` | json |
| `git show c7afe034:examples/embedding_text/metadata.json` | json |
| `git show c7afe034:examples/image_cv/depth_map.png` | png |
| `git show c7afe034:examples/image_cv/detect_input.png` | png |
| `git show c7afe034:examples/image_cv/detections.json` | json |
| `git show c7afe034:examples/image_cv/metadata.json` | json |
| `git show c7afe034:examples/image_generation/metadata.json` | json |
| `git show c7afe034:examples/image_generation/sd-turbo_mountain_lake.png` | png |
| `git show c7afe034:examples/text_classification/metadata.json` | json |
| `git show c7afe034:examples/text_classification/moderations.json` | json |
| `git show c7afe034:examples/text_rerank/metadata.json` | json |
| `git show c7afe034:examples/text_rerank/rerank.json` | json |
| `git show c7afe034:examples/text_summarization/metadata.json` | json |
| `git show c7afe034:examples/text_summarization/summary.json` | json |
| `git show c7afe034:examples/text_summarization/summary.txt` | txt |
| `git show c7afe034:images-test/01_aurora_fox.png` | png |
| `git show c7afe034:images-test/02_teacup_galaxy.png` | png |
| `git show c7afe034:images-test/03_lighthouse.png` | png |
