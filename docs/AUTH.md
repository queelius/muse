# Universal token set-algebra authorization

Muse replaces separate per-surface authentication switches with one
Boolean set algebra over a finite, runtime-discovered endpoint universe.
Every caller—anonymous, trusted-LAN, static token, or runtime-derived
subagent token—maps to a single subset `S ⊆ U`, and authorization is a
single membership test `e ∈ S(principal)`.

## The abstraction

### One model over a finite endpoint universe `U`

Previously, access control accumulated independent ad-hoc knobs:
`admin.token` (`MUSE_ADMIN_TOKEN`), `server.inference_token`
(`MUSE_INFERENCE_TOKEN`), `telemetry.require_auth`, and
`admin.trusted_cidrs`. Each surface had its own middleware, bypass rules,
and error paths, and none of them could express least-privilege agent
scopes such as "speech synthesis and forced alignment, no deletes, no
video generation."

In `src/muse/core/auth.py`, Muse compresses all of those knobs into one
function:

```text
principal  ──▶  S(principal) ⊆ U
allow(principal, e)  ⟺  e ∈ S(principal)
```

where `U` (`endpoint_universe()`) is the finite, deterministic tuple of
every HTTP endpoint Muse serves:

- **Static routes** across five groups (`discovery`, `telemetry`,
  `submit`, `auth`, `admin`). The `admin` endpoints are the rows of the
  admin operation table (`muse.admin.spec.ADMIN_OPS`), the same table that
  builds the routes and the management CLI, so a new admin route is in `U`
  without a second edit. Every management command (`muse pull`,
  `muse models ...`, `muse config ...`) calls one of these endpoints, so a
  token for it needs the matching `admin` scope. The `muse auth` commands
  run locally against `tokens.yaml` and need no server. And
- **Dynamic inference routes** discovered via AST from
  `muse.core.discovery.modality_discovery()` (each tagged
  `group="inference"` and `modality="<tag>"`).

The six groups (`discovery`, `inference`, `submit`, `telemetry`, `admin`,
`auth`) form a pairwise-disjoint partition of `U`. Any live HTTP
`(method, path)` is mapped into an `Endpoint` by
`classify_endpoint(method, path)` (exact match, `{param}` template match,
alternate-method match, then group-prefix fallback), so concrete paths
like `GET /v1/audio/speech/voices/narrator` inherit
`group="inference", modality="audio/speech"`.

Degenerate cases fall out without special-case branches:

| Concept | Set in `U` | Meaning |
| --- | --- | --- |
| Full admin / root | `*` (`U`) | Contains every endpoint in Muse. |
| Invalid, expired, or revoked token | `none` (`∅`) | Matches nothing (`Principal(kind="invalid", scope=EMPTY)`). |
| Anonymous caller | `S(anonymous)` | Unauthenticated peer; derived from `tokens.yaml` or legacy knobs. |
| Trusted-LAN caller | `S(trusted-lan)` | Direct non-proxied peer matching `admin.trusted_cidrs`; defaults to `*`. |

### Why finiteness matters

Because `U` is finite and known before a single model loads (and
`muse.core.auth` stays import-light with stdlib + `yaml` only), a
`ScopeExpr` can be evaluated over all of `U`:

- **Inspectable policies:** `muse auth explain <expr>` evaluates `S`
  against `U` and prints the endpoints granted.
- **Dead-rule detection:** `S.is_empty()` (`S == ∅`) immediately flags
  typos or contradictory intersections (for example `admin & inference`
  or `modality:does-not-exist/*`). `muse auth mint` rejects empty scopes
  by default instead of issuing a useless credential.
- **Containment and non-escalation:** `S₁.is_subset_of(S₂)` is checked
  over `U`, and child token attenuation is literally
  `S_parent & S_requested`.
- **Scoped discovery:** `/llms.txt` and `/v1/capabilities` filter
  advertised modalities and endpoints against `S(principal)` so agents
  only see routes they can actually invoke.

### Requests and routes

A request is decided exactly: `scope.matches(endpoint)` tests the concrete
method and path, and nothing else decides a request. The gateway
authorizes the path its router matched, character for character: a
request for `/v1/audio/speech/voices/a%3Fb` asks for the voice named
`a?b`, and a scope for `voices/a` does not grant it. Only a trailing `/`
is ignored.

Questions about a scope as a set are asked route by route over `U`. Most
elements of `U` are one path each, so the answer is exact. A templated
route such as `/v1/audio/speech/voices/{name}` stands for many request
paths, and a route pattern can grant all of them, none, or some. Each
route therefore gets one of three answers (`scope.cover(route)`):

| Answer | Example scope against `GET /v1/audio/speech/voices/{name}` |
| --- | --- |
| full | `GET /v1/audio/speech/voices/{name}`, `/v1/audio/speech/voices*`, `modality:audio/speech` |
| partial | `GET /v1/audio/speech/voices/narrator`, `/v1/audio/speech/voices/n*` |
| none | `POST /v1/audio/speech`, `modality:image/*` |

Operators combine the three answers as Kleene's strong three-valued
logic: `~` swaps full and none and keeps partial, `&` takes the lesser,
`|` the greater, and `a - b` is `a & ~b`. The set queries then err only
in the safe direction:

| Query | Says yes when | Never wrong about |
| --- | --- | --- |
| `is_universal()` | every route is granted in full | a scope that denies some request is never universal |
| `is_subset_of(other)` | `other` grants in full every route this scope reaches, or `other` is part of this scope's own expression (`other & x`, `other - x`) | a scope is never reported inside one that denies a request it grants |
| `is_empty()` | no route is reached at all | a scope that grants some request is never empty |
| `evaluate()` | lists every route reached, in full or in part | never omits a route the scope can use |

These answers are about requests to the routes of `U`. A path outside
`U` (classified by the group-prefix fallback) belongs to no set query; a
request for it is still decided exactly by `matches`.

What this costs: two scopes that name different paths under one templated
route are not compared with each other. `voices/narrator` is not reported
as a subset of `voices/n*`, although it is one, and `voices/narrator &
voices/other` is not reported empty, although it grants nothing. A route
pattern with a `[...]` class or longer than 256 characters is not
analysed and counts as partial on any templated route it could touch.

## Boolean set algebra grammar

Scope expressions are parsed by `parse_scope()` into an immutable
`ScopeExpr`. Invalid syntax, unknown atoms, or cyclic named-set
references raise `ScopeSyntaxError`.

### Atoms

| Atom | Examples | Matches |
| --- | --- | --- |
| Universal set | `*`, `all` | Every `e ∈ U` (`UNIVERSAL`). |
| Empty set | `none`, `empty` | No endpoint (`∅`, `EMPTY`). |
| Group | `discovery`, `inference`, `submit`, `telemetry`, `admin`, `auth` | All endpoints with `endpoint.group == <group>`. |
| HTTP method | `GET`, `POST`, `PUT`, `PATCH`, `DELETE` | All endpoints using that HTTP verb (standalone method atoms are uppercase). |
| Modality glob | `modality:audio/*`, `modality:audio/speech`, `modality:video/*` | Inference endpoints whose `modality` tag matches the case-sensitive `fnmatch` glob (`endpoint.modality` is `None` for non-inference groups). |
| Route glob / template | `/v1/audio/speech/voices*`, `POST /v1/audio/speech`, `GET /v1/audio/speech/voices/{name}`, `/v1/submit/{batch_id}/*` | Endpoints matching the optional HTTP method and normalized path pattern (exact path, `fnmatch` globs `*`/`?`/`[...]`, and `{param}` single-segment templates). |
| Named set | `voice`, `cheap-inference`, `read_only` | Alias defined under `sets:` in `tokens.yaml` (supports letters, digits, `_`, and `-` when declared in `sets:`). |

A concrete scope such as `/v1/audio/speech/voices/narrator` reaches `U`'s
`/v1/audio/speech/voices/{name}` in part (so dead-rule checks do not
reject it), while matching only `narrator` and rejecting
`/v1/audio/speech/voices/other` at request time. See
[Requests and routes](#requests-and-routes).

In a pattern, `{param}` matches one non-empty path segment, `*` matches
any run of characters including `/`, and `?` matches one character. A
request path is always literal: a request for the path spelled
`/v1/audio/speech/voices/{name}` asks for a voice with that name, and a
scope for `voices/narrator` does not grant it.

### Operators and precedence

From highest precedence (tightest binding) to lowest:

| Precedence | Operator | Associativity | Set meaning |
| --- | --- | --- | --- |
| 1 (highest) | `( ... )` | Grouping | Explicit grouping |
| 2 | `~X`, `!X` | Right-associative unary | Complement in `U`: `U \ X` |
| 3 | `A & B` | Left-associative binary | Intersection: `A ∩ B` |
| 4 | `A - B` | Left-associative binary | Difference: `A \ B` |
| 5 (lowest) | `A \| B` | Left-associative binary | Union: `A ∪ B` |

Because `&` binds tighter than `-` and `-` binds tighter than `|`:

- `discovery | telemetry & GET` parses as `discovery | (telemetry & GET)`.
- `(discovery | telemetry) & GET` restricts both groups to `GET`.
- `inference - modality:video/* - modality:image/*` left-associates as
  `(inference - modality:video/*) - modality:image/*`.

### YAML list shorthand

Anywhere a scope is accepted (`anonymous`, `trusted`, `sets`,
`tokens[].scope`, and `POST /v1/auth/derive`), you can pass a YAML or
JSON list of strings instead of one expression:

```yaml
scope:
  - "*"
  - "-admin"
  - "-auth"
```

Items without a leading `-` or `!` are unioned together; items starting
with `-` or `!` are subtracted from that union. Thus `["*", "-admin"]`
is equivalent to `* - admin`, and `[]` compiles to `none` (`∅`). A list
with *only* subtractions subtracts from `∅` and evaluates to `∅`—always
include a positive base such as `"*"` or `"inference"`.

### Practical scope recipes

| Role | Expression | Effect |
| --- | --- | --- |
| Voice-only agent | `discovery \| POST /v1/audio/speech \| GET /v1/audio/speech/voices*` | Can discover routes, synthesize speech, and list/read saved voices; cannot create or delete voices or call other modalities. |
| Read-only observer | `(discovery \| telemetry) & GET` | Can read capabilities, `/status`, `/snapshot.sqlite`, reports, traces, profiles, and logs; no `POST /v1/telemetry/logs-ticket`, no inference, no admin. |
| Cheap-inference-only | `discovery \| (inference - modality:video/* - modality:image/*)` | All inference modalities except video and image routes. |
| Non-destructive voice + batch | `(voice \| submit) - DELETE` | Combines named set `voice` with `/v1/submit` while blocking `DELETE` on voices and batches. |
| Operator without token minting | `["*", "-auth"]` | Full server and admin control, unable to inspect or derive subagent tokens. |

## Configuration and storage

### `~/.muse/tokens.yaml`

Muse resolves the token policy file from `auth.tokens_file`
(`MUSE_AUTH_TOKENS_FILE` env var or `auth.tokens_file` in
`~/.muse/config.yaml`), defaulting to `<catalog_dir>/tokens.yaml`
(`~/.muse/tokens.yaml`).

- **Permissions:** `muse auth mint --write` (via `write_token_entry`)
  writes the file atomically with mode `0600` inside a `0700` parent
  directory.
- **Hot reload:** `load_policy()` caches `tokens.yaml` by file identity
  (device, inode, mtime, size). Editing or atomically replacing the file
  takes effect on subsequent requests without restarting `muse serve`.
- **Hashed at rest and in memory:** Store `sha256:<64-hex>` digests
  (`hash_token()`), never raw tokens. Plaintext `secret:` is accepted
  for local testing and hashed on load, but `TokenSpec` never retains
  raw secrets in memory. Every comparison uses constant-time SHA-256
  `secrets.compare_digest` over UTF-8 digests (preventing timing leaks
  and handling non-ASCII header bytes safely).

Example `~/.muse/tokens.yaml`:

```yaml
# Default scope for unauthenticated callers (overrides env-derived defaults)
anonymous: discovery

# Scope for direct non-proxied clients matching admin.trusted_cidrs
trusted: "*"

# Reusable named sets (usable in anonymous, trusted, tokens, and other sets)
sets:
  voice: discovery | modality:audio/speech
  cheap_inference: discovery | (inference - modality:video/* - modality:image/*)
  observer: (discovery | telemetry) & GET

tokens:
  - name: operator
    sha256: "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
    scope: "*"

  - name: voice-agent
    sha256: "sha256:fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210"
    scope: (voice | submit) - DELETE

  - name: ci-eval
    id: tok_ci_nightly
    sha256: "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    scope:
      - cheap_inference
      - submit
      - "-DELETE"
    expires_at: "2027-01-01T00:00:00Z"

  - name: metrics-scraper
    sha256: "sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
    scope: observer
```

Token entry fields:

- `name` — human-readable label (defaults to `id` or `token-<idx>`).
- `id` — optional stable identifier (defaults to a deterministic
  `tok_<12hex>` derived from `sha256`).
- `sha256` (or `secret_sha256`) — recommended `"sha256:<64-hex>"` digest
  of the bearer token; `secret` (plaintext) is accepted as a fallback.
- `scope` — required scope string or YAML list shorthand.
- `expires_at`, `created_at` — optional ISO-8601 timestamps (UTC if
  naive) or Unix epoch seconds. Expired entries fail authentication as
  `invalid_token`.

### How env shorthands and legacy settings unify

Existing environment variables and `config.yaml` settings compile
directly into `AuthPolicy`—no migration is required for single-token
deployments:

| Setting / env var | Compiled effect in `AuthPolicy` |
| --- | --- |
| `MUSE_TOKEN` / `auth.token` | Adds a universal `*` token (`name: "token"`). |
| `MUSE_ADMIN_TOKEN` / `admin.token` | Adds a universal `*` token (`name: "admin"`). |
| `MUSE_INFERENCE_TOKEN` / `server.inference_token` | Adds an `inference \| submit` token (`name: "inference"`) and removes `inference \| submit` from the default `anonymous` scope. |
| `telemetry.require_auth` (`MUSE_TELEMETRY_REQUIRE_AUTH`, default `true`) | When `false` and `tokens.yaml` omits `anonymous:`, unions `telemetry` into the default `anonymous` scope. |
| `admin.trusted_cidrs` (`MUSE_ADMIN_TRUSTED_CIDRS`) | Maps direct clients in those CIDRs to `Principal(kind="trusted", scope=S(trusted))` (default `*`). Ignored whenever proxy forwarding headers (`X-Forwarded-For`, `Forwarded`, `CF-Connecting-IP`, `X-Real-IP`) are present. |

Default `anonymous` scope when `anonymous:` is omitted from
`tokens.yaml`:

```text
discovery
  | (inference | submit)   # included when server.inference_token is unset
  | telemetry              # included when telemetry.require_auth is false
```

Out of the box with zero configuration, `anonymous` receives
`discovery | inference | submit`, while `telemetry`, `admin`, and `auth`
remain closed by default.

**Explicit Bearer header beats LAN trust:** if a request supplies an
`Authorization: Bearer <token>` header, Muse always authenticates that
credential even when the client IP matches `admin.trusted_cidrs`. That
lets localhost agents and tests exercise restricted scopes without being
silently promoted to `trusted-lan`.

### HTTP status and error code semantics

`AuthPolicy.authorize()` evaluates every request to a deterministic
`AuthDecision` and returns Muse's standard OpenAI-shaped error envelope
(`{"error": {"code", "message", "type"}}`), never echoing any token:

| Condition | HTTP status | Error `code` | Meaning |
| --- | --- | --- | --- |
| `e ∈ S(principal)` | — (allowed) | — | Request proceeds; `principal` is attached to `request.state.auth_principal`. |
| Anonymous caller denied and **no** active token grants `e` (`not any_token_allows(e)`) | `503` | `admin_disabled` (for `admin`), `dashboard_closed` (for `telemetry`), `endpoint_disabled` (other groups) | Closed-by-default: no configured credential can reach this endpoint. |
| Anonymous caller denied and at least one active token grants `e` | `401` | `missing_token` | Endpoint is active, but the caller must present `Authorization: Bearer <token>`. |
| Bearer credential is unknown, malformed, expired, or revoked (`kind == "invalid"`, `S = ∅`) | `403` | `invalid_token` | Presented credential failed verification. |
| Valid token or `trusted-lan` caller, but `e ∉ S(principal)` | `403` | `insufficient_scope` | Caller authenticated, but their scope set does not include `(method, path)`. |

Two cases sit outside the table. With `telemetry.enabled` off, the
telemetry routes are not mounted and answer `404 not_found` to every
caller. A path under `/v1/admin`, `/v1/auth`, `/v1/telemetry` or
`/v1/submit` that names no route is still authorized as its group first,
so an anonymous caller sees that group's closed or `401` answer and a
caller with access sees `404`.

Example `403 insufficient_scope` response:

```json
{
  "error": {
    "code": "insufficient_scope",
    "message": "Token 'voice-agent' does not grant access to POST /v1/admin/models/kokoro-82m/disable",
    "type": "invalid_request_error"
  }
}
```

## Multi-agent token attenuation and scoped discovery

Orchestrator agents should not hand their own root or broad token to
short-lived subagents. Muse's `auth` group (`src/muse/cli_impl/auth_routes.py`)
exposes runtime attenuation backed by `DerivedTokenStore`:

| Method & path | Status | Purpose |
| --- | --- | --- |
| `GET /v1/auth/whoami` | `200 OK` | Inspect caller identity (`principal`), whether scope is `universal`, and evaluated `groups`, `modalities`, and `endpoints`. |
| `POST /v1/auth/derive` | `201 Created` | Mint an in-memory attenuated child token (`muse_d_...`) with `S_child = S_parent ∩ S_requested`. |
| `GET /v1/auth/tokens` | `200 OK` | List active token metadata (never secrets or hashes). Universal (`*`) callers see all active static and derived tokens; scoped callers see only their own token and transitive derived descendants. |
| `DELETE /v1/auth/tokens/{token_id}` | `200 OK` | Revoke a derived token and recursively cascade-revoke every descendant minted from it. Static tokens return `400 static_token` (edit `tokens.yaml` or env config instead). |

### Attenuation invariants

`DerivedTokenStore.derive()` enforces three mathematical invariants:

1. **Monotonic non-escalation:** `S_child = S_parent & S_requested`. Even
   if a caller requests `*`, the child can never exceed `S_parent`. This
   holds request by request, because the child's scope is that
   conjunction and nothing else.
2. **Non-empty check:** If `S_parent ∩ S_requested == ∅`, `POST /v1/auth/derive`
   rejects the request with `400 empty_scope` (syntax errors, and a
   requested scope longer than 8192 characters, return
   `400 invalid_scope`). An intersection of two different paths under one
   templated route is not detected as empty; the token is minted and
   grants nothing.
3. **Bounded lifetime:** `expires_at = min(now + min(ttl_seconds, max_ttl_seconds), parent.expires_at)`
   (`ttl_seconds` defaults to `3600.0` and must satisfy `0 < ttl_seconds <= 86400.0`).
   A child token can never outlive its parent.

Derived tokens live only in gateway memory (restarting `muse serve`
invalidates them), carry the `muse_d_` prefix, are returned verbatim
once in the `201 Created` response, and are stored only as `sha256:`
digests.

### Example: deriving and revoking a subagent token

Request payload for `POST /v1/auth/derive`:

```json
{
  "name": "tts-subagent",
  "scope": "discovery | POST /v1/audio/speech | submit - DELETE",
  "ttl_seconds": 1800
}
```

Example `201 Created` response:

```json
{
  "object": "auth.token.derived",
  "token": "muse_d_example_shown_once_save_now",
  "token_id": "tok_a1b2c3d4e5f6",
  "name": "tts-subagent",
  "scope": "discovery | POST /v1/audio/speech | submit - DELETE",
  "parent_id": "tok_0123456789ab",
  "expires_at": 1797219930.0,
  "endpoints_count": 15
}
```

`curl` workflow:

```bash
set -euo pipefail
base=${MUSE_SERVER:-http://127.0.0.1:8000}

# 1. Inspect caller identity and evaluated permissions
curl -fsS "$base/v1/auth/whoami" \
  -H "Authorization: Bearer $MUSE_ADMIN_TOKEN" | jq '{principal, universal, groups}'

# 2. Mint an attenuated child token for a voice subagent (30 min TTL)
derived=$(curl -fsS -X POST "$base/v1/auth/derive" \
  -H "Authorization: Bearer $MUSE_ADMIN_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{
    "name": "tts-subagent",
    "scope": "discovery | POST /v1/audio/speech | submit - DELETE",
    "ttl_seconds": 1800
  }')

child_token=$(printf '%s' "$derived" | jq -er '.token')
child_id=$(printf '%s' "$derived" | jq -er '.token_id')

# 3. Subagent inspects its own attenuated scope
curl -fsS "$base/v1/auth/whoami" \
  -H "Authorization: Bearer $child_token" | jq '{principal, modalities, groups}'

# 4. List active tokens visible in this delegation tree
curl -fsS "$base/v1/auth/tokens" \
  -H "Authorization: Bearer $MUSE_ADMIN_TOKEN" | jq '.data | map({token_id, name, source, scope})'

# 5. Cascade-revoke the subagent token and any grandchildren derived from it
curl -fsS -X DELETE "$base/v1/auth/tokens/$child_id" \
  -H "Authorization: Bearer $MUSE_ADMIN_TOKEN" | jq '{token_id, revoked_ids, revoked}'
```

### Scoped `/llms.txt` and `/v1/capabilities`

Because every discovered modality route belongs to `U`, discovery
endpoints (`GET /llms.txt`, `GET /llms-full.txt`, `GET /v1/capabilities`)
filter their advertised modalities and routes against the caller's
`S(principal)`:

- A caller holding `discovery | modality:audio/speech` sees only
  `audio/speech` and its permitted routes—not `image/generation`,
  `video/generation`, or `/v1/admin/*`.
- A templated route is advertised when the scope reaches any path under
  it: a caller scoped to `GET /v1/audio/speech/voices/narrator` sees
  `GET /v1/audio/speech/voices/{name}`. Advertising is not authorization;
  the request for another voice is still refused.
- Scoped agents avoid spending context tokens on routes they cannot call
  and avoid trial-and-error `403 insufficient_scope` retries.

### Safe `/v1/submit` step-level auth and batch isolation

`/v1/submit` dispatches multi-step DAGs inside the gateway, which would
be a privilege-escalation hole if authorization stopped at
`POST /v1/submit`. `src/muse/cli_impl/submit.py` closes both halves:

1. **Upfront step-level validation:** Before enqueueing a batch,
   `POST /v1/submit` classifies every step's `(method, path)` via
   `classify_endpoint()` and verifies `principal.allows(ep)`. If *any*
   step falls outside `S(principal)`, the entire batch is rejected
   atomically with `403 insufficient_scope` naming the offending step
   ID. A token with `submit | modality:audio/speech` cannot smuggle an
   `admin` or `video/generation` step inside a batch.
2. **Per-principal batch ownership isolation:** Every `BatchRecord`
   stores `owner_id` and `owner_name` from the submitting `Principal`.
   Universal (`*`) callers can inspect and manage all batches; scoped
   callers only see their own batches in `GET /v1/submit`, and
   attempting to read, download outputs from, or cancel another
   principal's batch via `GET /v1/submit/{batch_id}`,
   `GET /v1/submit/{batch_id}/steps/{step_id}/output`, or
   `DELETE /v1/submit/{batch_id}` returns `404 batch_not_found` (avoiding
   cross-caller existence leaks).

## CLI reference (`muse auth`)

`muse auth` (`src/muse/cli_impl/auth_cmd.py`) inspects and manages the
local set-algebra policy without starting a server or importing ML
libraries. Every subcommand supports `--json`.

### `muse auth explain`

Parse a scope expression against `U` (including named sets from
`tokens.yaml`) and print the canonical expression, counts, groups,
modalities, and endpoints granted. A route the scope reaches only in
part is marked `~` in the text output and carries `"partial": true` in
`--json` (`GET /v1/auth/whoami` marks its endpoints the same way):

```bash
# Inspect what a voice-only agent can call
muse auth explain 'discovery | POST /v1/audio/speech | GET /v1/audio/speech/voices*'

# Inspect a cheap-inference policy as JSON
muse auth explain 'inference - modality:video/* - modality:image/*' --json

# Catch a dead rule (S == ∅) before saving it to tokens.yaml
muse auth explain 'admin & inference'
```

### `muse auth check`

Evaluate whether a scope expression allows one concrete `METHOD PATH`
(exits `0` when `ALLOWED`, `1` when `DENIED`, `2` on syntax error):

```bash
# Verify a voice scope allows reading a specific saved voice
muse auth check 'discovery | GET /v1/audio/speech/voices*' GET /v1/audio/speech/voices/narrator

# Confirm a non-destructive batch scope rejects batch cancellation (exits 1)
muse auth check '(inference | submit) - DELETE' DELETE /v1/submit/batch_123

# Machine-readable check
muse auth check 'inference - modality:video/*' POST /v1/audio/speech --json
```

### `muse auth mint`

Generate a high-entropy `muse_...` bearer token, print the raw secret
once, and—when `--write` is passed—atomically upsert its `sha256:` entry
into `tokens.yaml` with mode `0600`. Refuses empty scopes (`S == ∅`)
unless `--allow-empty` is passed:

```bash
# Mint a voice-only token and write its sha256 entry to ~/.muse/tokens.yaml
muse auth mint \
  --name voice-agent \
  --scope 'discovery | modality:audio/speech | submit - DELETE' \
  --write

# Write to an explicit policy file
muse auth mint \
  --name observer \
  --scope '(discovery | telemetry) & GET' \
  --write \
  --file /etc/muse/tokens.yaml

# Preview token + YAML snippet without modifying disk
muse auth mint \
  --name ci-eval \
  --scope 'inference - modality:video/* - modality:image/*' \
  --json
```

### `muse auth policy`

Display the active unified policy loaded from environment variables,
`config.yaml`, and `tokens.yaml` (resolved file path, `anonymous` and
`trusted` scopes, named sets, and token metadata—never raw secrets or
hashes):

```bash
# Human-readable policy summary
muse auth policy

# Machine-readable policy dump
muse auth policy --json
```

## Prior art

- Restricting a credential by intersection is the attenuation idea of
  Macaroons (Birgisson et al., NDSS 2014). A macaroon holder adds caveats
  offline, and caveats only conjoin. Muse derives children at the server
  (`POST /v1/auth/derive`), keeps them in memory, and allows the full
  Boolean algebra in a scope because `U` is finite.
- The three route answers (full, partial, none) combine by Kleene's
  strong three-valued logic.

## Related documents

- [Configuration](CONFIG.md#auth) — `auth.tokens_file`, `admin.token`,
  `admin.trusted_cidrs`, `server.inference_token`, and
  `telemetry.require_auth`.
- [Agent discovery and model provenance](AGENT_DISCOVERY.md) — `/llms.txt`,
  `/v1/capabilities`, and scoped discovery.
- [AI-first API design and locality-aware scheduling](SCHEDULING.md) —
  `/v1/submit` batch/DAG execution and per-step validation.
- [Telemetry](TELEMETRY.md) — dashboard authentication and SSE log
  tickets.
