# Semantically Dumb, Physically Smart

My first instinct for Muse was: **keep the server dumb, give the AI agents rich telemetry, and let the agents schedule themselves.**

If an agent can see resident models, free VRAM, measured cold-load costs, and the `lru` eviction policy via `/status` and `/llms.txt`, it can reason that unloading and reloading weights is by far the dominant latency cost and batch its own work accordingly.

For a **single sequential agent**, that actually works remarkably well. Looking at `frodo`'s real traces from an asset-generation run:

- 10× `qwen3-tts-1.7b-voicedesign` (1 cold load, then 572 ms–1.73 s hot)
- 5× `stable-audio-open-1.0` (1 eviction + cold load, then ~17.5 s hot)
- 10× `whisper-base` (co-resided beside `stable-audio` at 9.03 GiB, 303–390 ms hot)

Zero thrashing. The agent planned well.

## Where client-side scheduling breaks

Two very ordinary scenarios break the "smart agent, dumb server" model immediately:

1. **Multi-agent blind spots (tragedy of the commons).**
   Agent A reads `/status`, sees free GPU memory, and begins 20 voice lines on `qwen3-tts-1.7b-voicedesign` (4.7 GiB). Two seconds later, Agent B reads `/status` and asks for 5 sound effects on `stable-audio-open-1.0` (8.6 GiB). Neither agent can see the other's *future* calls — only a point-in-time snapshot. Under naive FIFO/LRU waking, they ping-pong evictions (`TTS → SFX → TTS → SFX`), burning 20–40 seconds on every swap.
2. **Dynamic execution invalidates a priori plans.**
   Tasks finish earlier than expected, fail early, spawn follow-up steps, or arrive for a model that just happens to be hot right now. A static plan computed by one client before execution starts cannot react to what is actually queued across the machine five seconds later.

## The clean division of labor

You don't need Muse to become a complex workflow engine to solve either problem. Notice what *only* the agent knows versus what *only* the server knows:

| Responsibility | Owner | Why |
|---|---|---|
| **What and why** (which model/quality, interactive vs. background, semantic tradeoffs) | **AI agent** | Only the agent knows the goal and urgency. |
| **When and what stays in VRAM** (ordering queued work across all callers) | **Muse** | Only Muse sits at the choke point where every caller's pending work meets live VRAM. |

The crucial insight is that **VRAM locality scheduling needs zero domain semantics.** Muse does not need to understand TTS, SFX, OCR, or embeddings. Every pending request reduces to four physical numbers: `(model_id, memory_gb, priority, wait_time)`.

## Two thin layers

### Layer 1: Locality-biased capacity queueing (existing sync endpoints)

In `src/muse/cli_impl/queueing.py`, `CapacityNotifier` previously woke every parked waiter in a broadcast thundering herd whenever VRAM freed up. Replacing blind broadcast with a 3-tier waiter dispatch (`arm_waiter`) fixes multi-agent ping-pong transparently for every OpenAI SDK and `curl` client with zero API changes:

- **Tier 0 (Resident):** wake waiters whose `model_id` is already loaded first.
- **Tier 1 (Zero-eviction co-resident fit):** pack non-resident waiters whose `required_gb <= free_gb` without evicting anything.
- **Tier 2 (Eviction + anti-starvation aging):** pick the single winning cold model maximizing `queued_count * 10 + max_priority * 5 + oldest_age * 0.5`, with linear aging (`starvation_seconds = 30s`) guaranteeing that a long-waiting model eventually preempts a fresh burst and never starves.

### Layer 2: A thin async `/v1/submit` DAG queue

Sync HTTP requests still only show Muse the callers currently holding open sockets. For background or multi-asset work, `POST /v1/submit` lets any agent drop 1–100 heterogeneous steps referencing Muse's *existing* in-distribution endpoints (`method`, `path`, `body`, optional `depends_on`, `priority`, and server-side binary chaining via `files.<field>.from_step`), returning `202 Accepted` immediately.

Now Muse sees the **entire pending backlog across all agents**. Its online greedy scheduler applies the exact same 3-tier locality rule across all ready steps, dispatches in-process over ASGI (inheriting telemetry, profiles, and auth automatically), pipes binary outputs like WAV files from TTS straight into transcription or alignment without base64-bouncing megabytes through the LLM, and reacts immediately whenever a step finishes early or new work arrives for a currently hot model.

Keep the in-distribution modality endpoints as the primitive layer; put a thin, semantically dumb elevator scheduler above them.
