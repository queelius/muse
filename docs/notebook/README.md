# The Muse Notebook

> Notes from a day of tightening a self-hosted multimodal AI server running on one RTX 3060 (12 GiB) — mostly by deleting special cases and letting a few clean abstractions carry the weight.

Muse serves 30+ modalities (speech, transcription, forced alignment, SFX, chat, embeddings, vision, MIDI, documents) behind one HTTP gateway on a single consumer GPU. That constraint — **many heterogeneous models competing for 12 GiB of VRAM, called mostly by LLM agents** — turns out to be a surprisingly sharp lens for API and systems design.

Four themes kept recurring as we pared things down:

1. **[In-Distribution Affordances and the Two 400s](01-in-distribution.md)**
   Why pretrained LLMs reward familiar endpoints, how an automatic 1-to-1 HTTP-to-CLI projection kills drift, and how two trivial `400` lines in production logs exposed a 60-second GPU cold-load trap.
2. **[Don't Throw Away the Signal](02-profiles.md)**
   Empirical latency and VRAM measurements belong in durable, agent-readable metadata — not buried in rolling logs or polluted by co-resident neighbors.
3. **[Semantically Dumb, Physically Smart](03-locality.md)**
   Why "dumb server, smart agent" works for a single sequential caller, where it breaks under multi-agent contention and dynamic completion times, and how a 3-tier locality queue plus a thin `/v1/submit` DAG scheduler fixes both without teaching the server anything about modalities.
4. **[Compression as Architecture: A Finite Boolean Token Algebra](04-algebra.md)**
   Collapsing three ad-hoc authentication regimes into one set mapping `principal -> S ⊆ U` over a finite, AST-discovered endpoint universe — yielding exact policy inspection, scoped discovery, and mathematically non-escalatable subagent token attenuation (`S_child = S_parent ∩ X`) for free.

---

*Provenance*: Written alongside commits `5d0bb6a5` through `caf98039` in [muse](https://github.com/queelius/muse), verified live on `frodo` (RTX 3060 12 GiB). Technical reference specs live in [`docs/SCHEDULING.md`](../SCHEDULING.md), [`docs/AUTH.md`](../AUTH.md), and [`docs/AGENT_DISCOVERY.md`](../AGENT_DISCOVERY.md).
