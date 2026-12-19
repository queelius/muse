# GEMINI.md

Follow [AGENTS.md](AGENTS.md) as the single repository rulebook for project layout, coding conventions, testing, and commit style.

For architectural invariants and living subsystem references, read:

- [CLAUDE.md](CLAUDE.md) — concise architectural invariants and non-obvious contracts
- [docs/INTERNALS.md](docs/INTERNALS.md) — supervisor, gateway, worker lifecycle, `LoadDirector`, memory sizing, observability
- [docs/AUTH.md](docs/AUTH.md) — `MUSE_TOKEN`, `auth.db`, set-algebra scopes, single-point admission
- [docs/SCHEDULING.md](docs/SCHEDULING.md) — shared queue, broadcast capacity wakeups, `/v1/batches` DAG runner
- [docs/CONFIG.md](docs/CONFIG.md) — declarative settings registry and GPU/host configuration
- [docs/MODALITIES.md](docs/MODALITIES.md) — per-modality contracts and adding a modality
- [docs/MODEL_SCRIPTS.md](docs/MODEL_SCRIPTS.md) & [docs/RESOLVERS.md](docs/RESOLVERS.md) — drop-in scripts, `hf://`, `file://`, and `github://` packages
- [docs/AGENT_DISCOVERY.md](docs/AGENT_DISCOVERY.md) & [docs/TELEMETRY.md](docs/TELEMETRY.md) — `/llms.txt`, `/v1/capabilities`, error contract, MCP, dashboard
- [docs/HISTORY.md](docs/HISTORY.md) — git-anchored index of archived historical specs and plans
