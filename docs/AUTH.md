# Universal token set-algebra authorization

Muse authorizes every HTTP request through one Boolean set algebra over a
finite, runtime-discovered endpoint universe `U`. Every caller—anonymous,
static token (`MUSE_TOKEN` or `tokens.yaml`), or durable `auth.db`
account/derived token—maps to an exact subset `S ⊆ U`, and authorization at
gateway admission is one membership test `e ∈ S(principal)`.

## The abstraction

### One model over a finite endpoint universe `U`

In `src/muse/core/auth.py`, Muse models access control with one function:

```text
principal  ──▶  S(principal) ⊆ U
allow(principal, e)  ⟺  e ∈ S(principal)
```

where `U` (`endpoint_universe()`) is the finite, deterministic tuple of
every HTTP endpoint Muse serves:

- **Static routes** across five groups (`discovery`, `telemetry`,
  `batches`, `auth`, `admin`). `discovery` includes `/`,
  `/.well-known/muse.json`, `/health`, `/llms.txt`, `/v1/capabilities`,
  `/openapi.json`, `/docs`, `/redoc`, `/v1/models`, `/dashboard`,
  `/dashboard/{asset}`, `/dashboard/themes/{theme}`, and `/favicon.ico`.
  The `admin` endpoints are the rows of the admin operation table
  (`muse.admin.spec.ADMIN_OPS`), the same table that builds the routes and
  the management CLI, so a new admin route is in `U` without a second edit.
  Every management command (`muse pull`, `muse models ...`, `muse config ...`)
  calls one of these endpoints and sends `MUSE_TOKEN` (or `--token`).
  The `muse auth` commands run locally against `auth.db` / `tokens.yaml`
  and need no running server.
- **Dynamic inference routes** discovered via AST from
  `muse.core.discovery.modality_routes()` (each tagged `group="inference"`
  and `modality="<tag>"`).

The six groups (`discovery`, `inference`, `batches`, `telemetry`, `admin`,
`auth`) form a pairwise-disjoint partition of `U`. Any live HTTP
`(method, path)` maps to an `Endpoint` via `classify_endpoint(method, path)`
(exact match, `{param}` template match, alternate-method match, then
group-prefix fallback), so concrete paths like
`GET /v1/audio/speech/voices/narrator` resolve to
`GET /v1/audio/speech/voices/{name}` (`group="inference", modality="audio/speech"`).

### Closed-by-default and public shell endpoints

Muse is closed-by-default:

- `server.host` (`MUSE_HOST`) defaults to `127.0.0.1`.
- `auth.anonymous_scope` (`MUSE_ANONYMOUS_SCOPE`) defaults to `none` (`∅`).
- Only five static shell/liveness routes (`PUBLIC_SHELL_ENDPOINTS` in
  `src/muse/core/auth_middleware.py`) bypass authentication:
  `GET /health`, `GET /dashboard`, `GET /dashboard/{asset}`,
  `GET /dashboard/themes/{theme}`, and `GET /favicon.ico`.
- Every other route is gated once, at gateway admission
  (`AuthAdmissionMiddleware` / `require_admitted_principal`). Handlers read
  `request.state.auth_principal` and fail closed if it is absent.

| Concept | Set in `U` | Meaning |
| --- | --- | --- |
| Full admin / root | `*` (`U`) | Contains every endpoint in Muse. |
| Invalid, expired, or revoked token | `none` (`∅`) | Matches nothing (`Principal(kind="invalid", scope=EMPTY)`). |
| Anonymous caller | `S(anonymous)` | Unauthenticated peer; defaults to `none` (`∅`), configurable via `auth.anonymous_scope` or `tokens.yaml`. |

### Why finiteness matters

Because every atom names a finite subset of `U` (and `muse.core.auth` stays
import-light with stdlib + `yaml` only), every `ScopeExpr` evaluates to an
exact `frozenset[Endpoint]`:

- **Inspectable policies:** `muse auth explain <expr>` evaluates `S`
  against `U` and prints the exact endpoints granted.
- **Exact set queries:** `is_empty()`, `is_universal()`, `is_subset_of()`,
  and `evaluate()` are exact Boolean set operations over `U`. Dead rules
  (`admin & inference`, `modality:does-not-exist/*`) are caught immediately,
  and `muse auth mint` rejects empty scopes by default.
- **Monotonic non-escalation:** child token attenuation is literally
  `S_parent & S_requested`.
- **Scoped discovery:** `/llms.txt` and `/v1/capabilities` filter
  advertised modalities and endpoints against `S(principal)` so agents
  only see routes they can actually invoke.

## Boolean set algebra grammar

Scope expressions are parsed by `parse_scope()` into an immutable
`ScopeExpr`. Invalid syntax, unknown atoms, route wildcards, or cyclic
named-set references raise `ScopeSyntaxError`.

### Atoms

| Atom | Examples | Matches |
| --- | --- | --- |
| Universal set | `*`, `all` | Every `e ∈ U` (`UNIVERSAL`). |
| Empty set | `none`, `empty` | No endpoint (`∅`, `EMPTY`). |
| Group | `discovery`, `inference`, `batches`, `telemetry`, `admin`, `auth` | All endpoints with `endpoint.group == <group>`. |
| HTTP method | `GET`, `POST`, `PUT`, `PATCH`, `DELETE` | All endpoints using that HTTP verb (standalone method atoms are uppercase). |
| Modality glob | `modality:audio/*`, `modality:audio/speech`, `modality:video/*` | Inference endpoints whose `modality` tag matches the case-sensitive `fnmatch` glob (`endpoint.modality` is `None` for non-inference groups). |
| Exact route / template | `POST /v1/audio/speech`, `GET /v1/audio/speech/voices/{name}`, `/v1/batches/{batch_id}` | Endpoints in `U` matching the optional HTTP method and exact path or route template (no route globs `*`/`?`/`[...]`). |
| Named set | `voice`, `cheap-inference`, `read_only` | Alias defined under `sets:` in `tokens.yaml`. |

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

Anywhere a scope is accepted (`anonymous`, `sets`, `tokens[].scope`, and
`POST /v1/auth/derive`), you can pass a YAML or JSON list of strings
instead of one expression:

```yaml
scope:
  - "*"
  - "-admin"
  - "-auth"
```

Items without a leading `-` or `!` are unioned together; items starting
with `-` or `!` are subtracted from that union. Thus `["*", "-admin"]`
is equivalent to `* - admin`, and `[]` compiles to `none` (`∅`).

### Practical scope recipes

| Role | Expression | Effect |
| --- | --- | --- |
| Voice-only agent | `discovery \| POST /v1/audio/speech \| GET /v1/audio/speech/voices \| GET /v1/audio/speech/voices/{name}` | Can discover routes, synthesize speech, and list/read saved voices; cannot create or delete voices or call other modalities. |
| Read-only observer | `(discovery \| telemetry) & GET` | Can read capabilities, `/status`, `/snapshot.sqlite`, reports, traces, profiles, and logs; no `POST /v1/telemetry/logs-ticket`, no inference, no admin. |
| Cheap-inference-only | `discovery \| (inference - modality:video/* - modality:image/*)` | All inference modalities except video and image routes. |
| Non-destructive voice + batch | `(voice \| batches) - DELETE` | Combines named set `voice` with `/v1/batches` while blocking `DELETE` on voices and batches. |
| Operator without token minting | `["*", "-auth"]` | Full server and admin control, unable to inspect or derive subagent tokens. |

## Configuration and storage

### Single bearer token (`MUSE_TOKEN`)

For single-operator deployments, set `MUSE_TOKEN` (or `auth.token` in
`~/.muse/config.yaml`). That registers one universal `*` token owned by
the `root` account. The generated CLI, `AdminClient`, `muse mcp`, and
dashboard all read `MUSE_TOKEN`.

| Setting / env var | Effect |
| --- | --- |
| `auth.token` / `MUSE_TOKEN` | Registers a universal `*` bearer token (`account_id: "root"`). |
| `auth.anonymous_scope` / `MUSE_ANONYMOUS_SCOPE` | Scope granted to unauthenticated callers when `tokens.yaml` omits `anonymous:`. Defaults to `none` (`∅`); set e.g. `discovery` for public docs. |
| `auth.db_path` / `MUSE_AUTH_DB` | Path to the `0600` SQLite WAL store (default `<catalog_dir>/auth.db`). |
| `auth.tokens_file` / `MUSE_AUTH_TOKENS_FILE` | Optional YAML policy file for `anonymous`, `sets`, and static tokens (default `<catalog_dir>/tokens.yaml`). |

### Local development mode (`muse serve --dev`)

For quick local-only development without managing tokens, pass `--dev` to
`muse serve`:

```bash
muse serve --dev
```

`--dev` overrides `auth.anonymous_scope` to `*` for that server process only
(without modifying `config.yaml` or `tokens.yaml`), granting unauthenticated
access to discovery, telemetry, inference, and admin endpoints, and logs a
prominent startup warning (plus an extra danger warning when binding to a
non-loopback host such as `0.0.0.0` or `::`). Without `--dev`, Muse remains
closed-by-default (`auth.anonymous_scope: none`, `127.0.0.1`). Do not use
`--dev` on untrusted networks.

### Durable accounts and tokens (`<catalog_dir>/auth.db`)

`src/muse/core/auth_db.py` persists accounts, CLI-minted tokens, and
HTTP-derived subagent tokens in an isolated `0600` SQLite WAL database
(`<catalog_dir>/auth.db`, with `-wal` and `-shm` sidecars also kept
`0600`):

- **Hashed at rest:** Only `sha256:<64-hex>` digests are stored, never
  raw tokens. Verification uses constant-time `secrets.compare_digest`.
- **Accounts (`account_id`):** Every token belongs to an account (default
  `root` for `MUSE_TOKEN`; `muse auth mint --account <id>` assigns or
  creates an account). Derived tokens inherit their parent's `account_id`.
- **Durable delegation & cascade revocation:** Derived tokens survive
  `auto_reload_on_idle` and server restarts. Revoking a token (or
  disabling an account via `muse auth disable-account <id>`) atomically
  revokes all transitive descendants via a recursive CTE, zeroes
  `secret_sha256`, and immediately invalidates any SSE log tickets minted
  by those tokens.

### Optional static policy file (`<catalog_dir>/tokens.yaml`)

When present, `tokens.yaml` supplies `anonymous:` (overriding
`auth.anonymous_scope`), reusable `sets:`, and optional static `tokens:`
entries. `load_policy()` caches `tokens.yaml` by file identity (device,
inode, mtime, size), so edits take effect on subsequent requests without
restarting `muse serve`.

Example `~/.muse/tokens.yaml`:

```yaml
# Default scope for unauthenticated callers (overrides auth.anonymous_scope)
anonymous: discovery

# Reusable named sets (usable in anonymous, tokens, auth.db scopes, and derive)
sets:
  voice: discovery | modality:audio/speech
  cheap_inference: discovery | (inference - modality:video/* - modality:image/*)
  observer: (discovery | telemetry) & GET

tokens:
  - name: operator
    account_id: ops
    sha256: "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
    scope: "*"

  - name: voice-agent
    account_id: voice-svc
    sha256: "sha256:fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210"
    scope: (voice | batches) - DELETE
    expires_at: "2027-01-01T00:00:00Z"
```

Token entry fields: `name`, optional `id`, optional `account_id`,
`sha256` (or `secret_sha256`; plaintext `secret` is accepted for local
testing and hashed on load), `scope`, and optional `expires_at` /
`created_at` (ISO-8601 or Unix epoch seconds).

### HTTP status and error code semantics

`AuthPolicy.authorize()` evaluates every request at admission and returns
Muse's standard OpenAI-shaped error envelope
(`{"error": {"code", "message", "type", "retryable": false}}`), never
echoing any token:

| Condition | HTTP status | Error `code` | Meaning |
| --- | --- | --- | --- |
| `e ∈ S(principal)` | — (allowed) | — | Request proceeds; `principal` is attached to `request.state.auth_principal`. |
| Anonymous caller denied and **no** active token grants `e` | `503` | `admin_disabled` (`admin`), `dashboard_closed` (`telemetry`), `endpoint_disabled` (other groups) | Closed-by-default: no configured credential can reach this endpoint. |
| Anonymous caller denied and at least one active token grants `e` | `401` | `missing_token` | Endpoint is active; caller must present `Authorization: Bearer <token>`. |
| Bearer credential is unknown, malformed, expired, revoked, or belongs to a disabled account | `403` | `invalid_token` | Presented credential failed verification. |
| Valid token, but `e ∉ S(principal)` | `403` | `insufficient_scope` | Caller authenticated, but their scope set does not include `(method, path)`. |

Example `403 insufficient_scope` response:

```json
{
  "error": {
    "code": "insufficient_scope",
    "message": "Token 'voice-agent' does not grant access to POST /v1/admin/models/kokoro-82m/disable",
    "type": "invalid_request_error",
    "retryable": false
  }
}
```

## Multi-agent token attenuation and scoped discovery

Orchestrator agents should not hand their own root or broad token to
short-lived subagents. Muse's `auth` group (`src/muse/cli_impl/auth_routes.py`)
exposes runtime attenuation backed by `AuthDB`:

| Method & path | Status | Purpose |
| --- | --- | --- |
| `GET /v1/auth/whoami` | `200 OK` | Inspect caller identity (`principal`, `account_id`), whether scope is `universal`, and evaluated `groups`, `modalities`, and `endpoints`. |
| `POST /v1/auth/derive` | `201 Created` | Mint a durable attenuated child token (`muse_d_...`) in `auth.db` with `S_child = S_parent ∩ S_requested` and inherited `account_id`. |
| `GET /v1/auth/tokens` | `200 OK` | List active token metadata (never secrets or hashes). Universal (`*`) callers see all active static and `auth.db` tokens; scoped callers see only their own token and transitive derived descendants. |
| `DELETE /v1/auth/tokens/{token_id}` | `200 OK` | Revoke an `auth.db` token and recursively cascade-revoke every descendant minted from it. Static tokens return `400 static_token` (edit `tokens.yaml` or env config instead). |

### Attenuation invariants

1. **Monotonic non-escalation:** `S_child = S_parent & S_requested`. Even
   if a caller requests `*`, the child can never exceed `S_parent`.
2. **Non-empty check:** If `S_parent ∩ S_requested == ∅`, `POST /v1/auth/derive`
   rejects the request with `400 empty_scope` (syntax errors or scopes
   longer than 8,192 characters return `400 invalid_scope`).
3. **Bounded lifetime and inherited account:** `expires_at = min(now + min(ttl_seconds, max_ttl_seconds), parent.expires_at)`
   (`ttl_seconds` defaults to `3600.0`, `0 < ttl_seconds <= 86400.0`), and
   `account_id` is inherited from the parent token.
4. **Live lineage:** a derived token authenticates only while every ancestor
   does. Stored ancestors must be unrevoked and unexpired, and a static root
   (`MUSE_TOKEN` / `auth.token`, or a `tokens.yaml` entry) must still be
   configured, so replacing or removing a static token also ends the tokens
   derived from it.

### Example: deriving and revoking a subagent token

Request payload for `POST /v1/auth/derive`:

```json
{
  "name": "tts-subagent",
  "scope": "discovery | POST /v1/audio/speech | batches - DELETE",
  "ttl_seconds": 1800
}
```

Example `201 Created` response:

```json
{
  "object": "auth.token.derived",
  "token": "muse_d_example_shown_once_save_now",
  "token_id": "tok_a1b2c3d4e5f6",
  "account_id": "root",
  "name": "tts-subagent",
  "scope": "discovery | POST /v1/audio/speech | batches - DELETE",
  "parent_id": "tok_0123456789ab",
  "expires_at": 1797219930.0,
  "endpoints_count": 15
}
```

`curl` workflow:

```bash
set -euo pipefail
base=${MUSE_SERVER:-http://127.0.0.1:6873}

# 1. Inspect caller identity and evaluated permissions
curl -fsS "$base/v1/auth/whoami" \
  -H "Authorization: Bearer $MUSE_TOKEN" | jq '{principal, universal, groups}'

# 2. Mint an attenuated child token for a voice subagent (30 min TTL)
derived=$(curl -fsS -X POST "$base/v1/auth/derive" \
  -H "Authorization: Bearer $MUSE_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{
    "name": "tts-subagent",
    "scope": "discovery | POST /v1/audio/speech | batches - DELETE",
    "ttl_seconds": 1800
  }')

child_token=$(printf '%s' "$derived" | jq -er '.token')
child_id=$(printf '%s' "$derived" | jq -er '.token_id')

# 3. Subagent inspects its own attenuated scope
curl -fsS "$base/v1/auth/whoami" \
  -H "Authorization: Bearer $child_token" | jq '{principal, modalities, groups}'

# 4. List active tokens visible in this delegation tree
curl -fsS "$base/v1/auth/tokens" \
  -H "Authorization: Bearer $MUSE_TOKEN" | jq '.data | map({token_id, account_id, name, source, scope})'

# 5. Cascade-revoke the subagent token and any grandchildren derived from it
curl -fsS -X DELETE "$base/v1/auth/tokens/$child_id" \
  -H "Authorization: Bearer $MUSE_TOKEN" | jq '{token_id, revoked_ids, revoked}'
```

### Scoped `/llms.txt` and `/v1/capabilities`

Because every discovered modality route belongs to `U`, discovery
endpoints (`GET /llms.txt`, `GET /v1/capabilities`) filter their
advertised modalities and routes against the caller's `S(principal)`:

- A caller holding `discovery | modality:audio/speech` sees only
  `audio/speech` and its permitted routes—not `image/generation`,
  `video/generation`, or `/v1/admin/*`.
- Scoped agents avoid spending context tokens on routes they cannot call
  and avoid trial-and-error `403 insufficient_scope` retries.

### Safe `/v1/batches` step-level auth and account isolation

`/v1/batches` dispatches multi-step DAGs inside the gateway, which would
be a privilege-escalation hole if authorization stopped at
`POST /v1/batches`. `src/muse/cli_impl/batches.py` closes both halves:

1. **Upfront step-level validation:** Before enqueueing a batch,
   `POST /v1/batches` classifies every step's `(method, path)` via
   `classify_endpoint()` and verifies `principal.allows(ep)`. If *any*
   step falls outside `S(principal)`, the entire batch is rejected
   atomically with `403 insufficient_scope` naming the offending step ID.
2. **Account-keyed batch ownership isolation:** Every `BatchRecord`
   stores `owner_id` keyed on the submitting caller's `account_id`.
   Universal (`*`) callers can inspect and manage all batches; scoped
   callers only see their own account's batches in `GET /v1/batches`, and
   attempting to read, download outputs from, or cancel another account's
   batch returns `404 batch_not_found`.

## CLI reference (`muse auth`)

`muse auth` (`src/muse/cli_impl/auth_cmd.py`) inspects and manages the
local policy and `auth.db` without starting a server or importing ML
libraries. Every subcommand supports `--json`.

| Command | Purpose |
| --- | --- |
| `muse auth explain <expr>` | Parse a scope expression against `U` and print canonical form, groups, modalities, and exact endpoints. |
| `muse auth check <expr> <METHOD> <PATH>` | Test whether `<expr>` allows one `METHOD PATH` (exit 0 allowed, 1 denied, 2 syntax error). |
| `muse auth mint --name N --scope S [--account A] [--ttl SEC] [--write] [--db PATH] [--file PATH]` | Generate a `muse_...` bearer token, print the raw secret once, and with `--write` persist its SHA-256 digest into `auth.db` (or `--file` `tokens.yaml`). Refuses empty scopes unless `--allow-empty`. |
| `muse auth list [--account A]` | List active static and `auth.db` tokens (never secrets or hashes). |
| `muse auth revoke <token_id>` | Cascade-revoke an `auth.db` token and all derived descendants atomically. |
| `muse auth accounts` | List accounts stored in `auth.db`. |
| `muse auth disable-account <account_id>` | Disable an account and cascade-revoke every active token belonging to it. |
| `muse auth policy` | Display the active policy (`auth.db` path, `tokens.yaml` path, `anonymous` scope, named sets, and active tokens). |

Examples:

```bash
# Inspect what a voice-only agent can call
muse auth explain 'discovery | modality:audio/speech'

# Confirm a non-destructive batch scope rejects batch cancellation (exits 1)
muse auth check '(inference | batches) - DELETE' DELETE /v1/batches/batch_123

# Mint a durable token into auth.db under account "voice-svc"
muse auth mint \
  --name voice-agent \
  --account voice-svc \
  --scope 'discovery | modality:audio/speech | batches - DELETE' \
  --write

# List active tokens and cascade-revoke one
muse auth list --account voice-svc
muse auth revoke tok_a1b2c3d4e5f6

# Inspect accounts or disable an entire account
muse auth accounts
muse auth disable-account voice-svc

# Inspect the active combined policy
muse auth policy --json
```

## Prior art

- Restricting a credential by intersection is the attenuation idea of
  Macaroons (Birgisson et al., NDSS 2014). A macaroon holder adds caveats
  offline, and caveats only conjoin. Muse derives children at the server
  (`POST /v1/auth/derive`), persists them in `auth.db`, and allows the
  full Boolean algebra over exact finite subsets of `U`.

## Related documents

- [Configuration](CONFIG.md#auth) — `auth.db_path`, `auth.tokens_file`,
  `auth.token`, and `auth.anonymous_scope`.
- [Agent discovery and model provenance](AGENT_DISCOVERY.md) — `/llms.txt`,
  `/v1/capabilities`, and scoped discovery.
- [AI-first API design and request scheduling](SCHEDULING.md) —
  `/v1/batches` batch/DAG execution and per-step validation.
- [Telemetry](TELEMETRY.md) — dashboard authentication and principal-bound
  SSE log tickets.
