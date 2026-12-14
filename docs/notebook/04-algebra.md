# Compression as Architecture: A Finite Boolean Token Algebra

Good abstractions don't just add power — they **delete special cases**.

Before we unified Muse's authentication, the server had grown three separate, slightly inconsistent auth mechanisms:

1. `admin.token` (`MUSE_ADMIN_TOKEN`) — closed-by-default `503` on `/v1/admin/*`
2. `telemetry.require_auth` + `admin.token` — closed-by-default `503` on `/status`, `/snapshot.sqlite`, `/v1/telemetry/*`
3. `server.inference_token` (`MUSE_INFERENCE_TOKEN`) — open-by-default on modality inference routes and `/v1/submit`
4. Plus `admin.trusted_cidrs` checked separately in all three places.

Each had its own helper, its own error messages, its own gateway `if / elif / else` branch, and none of them could express something as ordinary as *"a voice-only agent token"* or *"read-only telemetry without admin rights."*

## One mapping: `principal -> S ⊆ U`

Step back and look at what all three systems were trying to do. Every HTTP request targets an endpoint `e = (method, path, group, modality)` and carries a caller identity (`principal`). Authorization is just set membership:

$$e \in S(\text{principal})$$

Both extreme cases fall out as degenerate instances of the exact same mapping:

- **Universal set (`*` = $U$):** a root/admin token (or trusted LAN by default) — matches everything.
- **Empty set (`none` = $\emptyset$):** an invalid or revoked token — matches nothing.
- **Anonymous** and **trusted-LAN** aren't special code paths; they are just principals with their own sets (`S(anonymous)` and `S(trusted)`).

Even better: **Muse's endpoint universe $U$ is finite and known at runtime.** Combining the static gateway, telemetry, submit, auth, and admin routes with AST-discovered modality routes yields a concrete set of **91 endpoints**.

## Why finiteness changes everything

Over a finite universe $U$, a Boolean set algebra `(U, ∅, |, &, -, ~)` isn't a fuzzy regex matcher — every scope expression evaluates to an **exact, finite subset of endpoints**.

Atoms are `*`, `none`, groups (`discovery`, `inference`, `submit`, `telemetry`, `admin`, `auth`), HTTP methods (`GET`, `POST`, `PATCH`, `DELETE`), modality globs (`modality:audio/*`), route globs (`POST /v1/audio/speech`), and operator-defined named sets. Precedence is standard (`(...)` / `~` > `&` > `-` > `|`).

That gives four capabilities almost for free:

1. **Concrete inspection and dead-rule checks.**
   `muse auth explain "modality:audio/speech | submit - DELETE"` evaluates against the live universe and prints the exact **11 / 91 endpoints** it grants. An impossible rule like `admin & inference` evaluates to $\emptyset$ and is caught immediately before deployment.
2. **Zero-noise scoped discovery for LLMs.**
   When an agent calls `GET /v1/capabilities` or `GET /llms.txt` with a scoped Bearer token, Muse filters the returned modalities, routes, models, and links to $S(\text{caller})$. A voice-only agent sees only voice endpoints — fewer wasted context tokens and zero accidental `403`s.
3. **Safe `/v1/submit` composition.**
   `POST /v1/submit` validates every step in a batch against `principal.allows(step_endpoint)` upfront — eliminating privilege escalation through the batch endpoint — and isolates batch reads/cancellations by `owner_id` (while `*` sees all).
4. **Monotonic subagent attenuation ($S_{\text{child}} = S_{\text{parent}} \cap X$).**
   A parent agent can call `POST /v1/auth/derive` with a narrower scope and TTL to mint an ephemeral child token for a subagent. Because $S_{\text{parent}} \cap X \subseteq S_{\text{parent}}$ holds by set theory, **privilege escalation is mathematically impossible** even if the caller asks for `*`. Revoking a token (`DELETE /v1/auth/tokens/{id}`) recursively cascades to every descendant in its derivation tree.

## The compression win

In the gateway (`src/muse/cli_impl/gateway.py`), `admin/auth.py`, `dashboard_auth.py`, and `agent_routes.py`, three ad-hoc auth paths collapsed into a single `load_policy().authorize(endpoint, ...)` call. Every token is stored and compared only as a fixed-length SHA-256 digest via `secrets.compare_digest` (constant time, safe for non-ASCII headers, zero plaintext secrets required on disk in `~/.muse/tokens.yaml`). Existing `MUSE_ADMIN_TOKEN`, `MUSE_INFERENCE_TOKEN`, `telemetry.require_auth`, and `admin.trusted_cidrs` simply compile into the same policy object with zero special cases left in the hot path.

When an abstraction simultaneously deletes branching, hardens security, and unlocks scoped discovery and subagent delegation without adding domain complexity, you know you found the right grain of the problem.
