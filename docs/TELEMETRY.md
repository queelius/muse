# Request telemetry and GPU working-set traces

Muse records structured request, model-lifecycle, and resource events in
`<catalog_dir>/telemetry.db`. The store uses SQLite WAL mode and is safe to
query while `muse serve` is running. Retention defaults to seven days.

The dashboard and `muse telemetry` CLI query the same store. Use the
[CLI](#cli) or [HTTP API](#http-endpoints) to inspect the recorded data.

- Request traces include end-to-end latency, time queued, cold load and
  worker forwarding, and the models evicted for a request under either
  `lru` or `fewest`.
- Resource samples report RAM and VRAM. Sampling runs more frequently
  during requests. Each request's peak VRAM is the highest **device-wide**
  value observed during its lifetime. Concurrent requests can share the
  same peak. On a CPU-only host or when NVML is unavailable, VRAM
  values remain null.
- The dashboard adds the live resident set, current queues and worker
  logs. Check `dropped_events` in `GET /status` for missed
  telemetry under load.

For streaming responses, end-to-end and forward latency run until the stream
closes (normal completion, downstream disconnect, or upstream failure). A
trace's `stream` field still distinguishes streaming and buffered requests.

## CLI

Every observability HTTP endpoint projects 1-to-1 to the CLI (using
`MUSE_SERVER` / `--server` and `MUSE_TOKEN` / `--token`; pass `--offline`
on store-backed read commands to query the local `telemetry.db` directly
without a running server):

```bash
muse status                                        # GET /status
muse status --model kokoro-82m --json
muse telemetry report --window 24h                 # GET /v1/telemetry/report
muse telemetry traces --window 6h --limit 100      # GET /v1/telemetry/traces
muse telemetry traces --model kokoro-82m --errors-only --json
muse telemetry series --metric vram --window 1h    # GET /v1/telemetry/series
muse telemetry profiles                            # GET /v1/telemetry/profiles
muse telemetry logs kokoro-82m --limit 50          # GET /v1/telemetry/logs/{model}
muse telemetry logs kokoro-82m --follow            # live SSE stream
muse telemetry snapshot ./snapshot.sqlite          # GET /snapshot.sqlite
muse telemetry db                                  # GET /v1/admin/telemetry/db (server telemetry.db stats)
muse telemetry export trace.json --since 7d --format json
muse telemetry export trace.csv --since 7d --format csv
muse telemetry prune --older-than 14d --dry-run
muse telemetry prune --older-than 14d
```

Exports and snapshots refuse to overwrite an existing path unless `--force` is supplied.

`status` renders live models, workers, memory pools, and recent events.
`report` produces the cold/hot comparison table suited to a benchmark or blog
post. `traces` retains individual measurements (filterable by `--model`,
`--modality`, `--request-id`, and `--errors-only`). `series` renders a terminal
graph for `vram`/`ram` or a bucketed table for other metrics. `snapshot`
downloads the server's cached SQLite export for offline SQL analysis.

Report rows sourced solely from the new request trace fields are labeled
`measured`. Pre-upgrade rows are labeled `estimated`: Muse combines recorded
legacy model-load duration with historical forward latency and parses lifecycle
eviction reasons rather than silently presenting that reconstruction as an exact
request trace. Rows spanning both pre-upgrade and post-upgrade requests in the
same window are labeled `mixed`.

## HTTP endpoints

When `telemetry.enabled` is true, check `GET /.well-known/muse.json` for
all diagnostic links and caller `auth`. The data routes share the
[dashboard access rules](#dashboard-authentication).

### Available routes

- `GET /dashboard` — public, read-only HTML page. It polls `/status` and
  fetches buffered logs on demand.
- `GET /dashboard/{file}` and `GET /dashboard/themes/{theme}.css` — public
  stylesheet, script, theme list and themes for the page.
- `GET /status` — current inventory (`pools`, `workers`, `models`, `active`,
  `waiting`, `loading`) and five recent events. `?recent=0` omits the tail
  (max 50). With `server.gpu_claims` on, each GPU pool lists the `claims` of
  every program on that card. `?model=<id>` scopes `models`, `workers`, and `recent`. Pools,
  `loading`, `active`, `waiting` and `dropped_events` remain global. An unknown
  ID returns 404.
- `GET /snapshot.sqlite` — a [cached SQLite download](#offline-analysis)
  with the same access requirements and a fixed time window.
- `GET /v1/telemetry/report?window=24h` — cold/hot latency, peak VRAM,
  and request-linked eviction summary grouped by request modality and model.
  `window` accepts durations (`1h`, `24h`, `7d`) or seconds.
- `GET /v1/telemetry/series?metric=vram&window=1h` — bucketed time
  series (`vram`, `ram`, `latency`, `request_rate`, `load_evict`).
- `GET /v1/telemetry/profiles?model=<id>` — durable per-model, per-pool
  performance profiles (`cold_load_ms`, `hot_p50_ms`, `hot_p95_ms`,
  `actual_vram_gb`, `peak_vram_gb`, `samples`) persisted in
  `<catalog_dir>/model-profiles.json` beyond the rolling telemetry window.
  Each profile records `measured_under`: the muse version, the model
  `revision` and `artifacts` digest (the `X-Muse-Model-Revision` and
  `X-Muse-Model-Artifacts` values), the `pool`, and the operator pins
  `device_override` and `gpu_layers_override`. On read, each profile gets
  `stale`. When any of these differs from the present, `stale` is true and
  `stale_reasons` lists each change, such as `muse_version: 0.70.1 -> 0.71.0`.
  A profile written before stamps existed is stale with reason `unstamped`.
  Stale numbers stay published. `/llms.txt` marks them `(stale)`.
  A new probe or live request under a different stamp starts that profile's
  samples over, so averages never mix conditions. Boot sync from catalog
  measurements and `telemetry.db` fills only unstamped profiles.
  Run `muse models probe <id>` to re-measure.
  A model's profile is published only for its own pool. A model with an
  unknown pool shows a profile only when it has exactly one.
- `GET /v1/telemetry/traces?window=24h&limit=100&model=<id>&modality=<m>`
  — newest recorded requests. Add `errors_only=true` to find recorded HTTP
  statuses of 400 or above, or `request_id=<X-Muse-Request-Id>` for an exact
  match. All filters apply before the limit.
- `GET /v1/telemetry/logs/{model}?limit=50` — latest 1 to 500 buffered lines
  as JSON (`{"model", "log_key", "lines", "truncated"}`). Pass `?follow=true`
  or `Accept: text/event-stream` for a live SSE stream (authenticated by
  `?ticket=` or `Authorization: Bearer`). Colocated models share a worker and
  `log_key`. Treat output as sensitive, untrusted data.
- `POST /v1/telemetry/logs-ticket` — mint a short-lived ticket for browser
  `EventSource` log streaming.

## Live inventory

`active` counts requests holding models. `waiting` counts requests at
concurrency gates. `loading` lists models being loaded. Callers waiting
solely for capacity or a cold load are outside both counts.

- `pools.cpu` and `pools.cuda` give physical capacity, live free memory, the configured budget,
  headroom and in-flight reservations. `loadable_gb` estimates how much can
  load without an eviction, using the smaller of live free memory and the
  remaining budget when both exist. Other processes can change this at any
  time. A budget alone can supply an estimate when a live reading is missing.
- Each model reports its pool and `memory_gb` in GiB. These are a charge for
  a resident and estimates for a cold load. A null pool means placement is
  unknown. `unservable_reason` is the supervisor's last known constraint.
  `last_cold_load_seconds` and `last_forward_ms` come from the latest recorded
  load and successful request on that pool. Times refer to separate events.
  Old requests without a recorded pool provide no pool-specific timing.
- For a resident, `idle_remaining_seconds` counts down to idle eligibility.
  It is null during inference or with no timeout. A request release restarts
  the clock. A status read or repeat warmup leaves it unchanged. At zero the
  next sweep can unload the model. `idle_sweep_interval_seconds` gives the
  sweep cadence. While `worker_busy` is true, another model in that process
  can keep an idle resident in memory. A new load can evict idle models
  before the timeout.

## Offline analysis

Download `GET /snapshot.sqlite` for a standalone SQLite file. The server's
`telemetry.db` is the live store. There is no `/snapshot.db` alias.
The first read builds the export. Reads after 60 seconds return the last
complete file and start a single background refresh. The file may be older
after an idle period or failed refresh. `X-Muse-Snapshot-Age` reports seconds
since export. Sending the previous `ETag` in `If-None-Match` yields HTTP 304 for unchanged bytes.

The file contains `models` and `pools` at export, up to 24 hours of
`events`, a `requests` view and up to one hour of resource `samples`.
Each history table keeps at most 20,000 newest rows. `metadata` includes
`generated_at`, cutoff times, truncation flags and the recorder's dropped
event count. The file has a 16 MiB size limit. A failed initial build returns
503. Later failures leave the last complete file available. Times use Unix
seconds. The export excludes log lines and request and response bodies.

Use curl and the SQLite CLI on a trusted connection. Send
`-H "Authorization: Bearer $MUSE_TOKEN"` (or a token covering `telemetry`).

```bash
base=${MUSE_SERVER:-http://127.0.0.1:8000}
curl -fsS -H "Authorization: Bearer $MUSE_TOKEN" "$base/snapshot.sqlite" -o snapshot.sqlite
sqlite3 -readonly snapshot.sqlite 'SELECT key, value FROM metadata'
sqlite3 -readonly snapshot.sqlite '
  SELECT model_id, pool, count(*) AS requests, sum(cold) AS cold,
         round(avg(forward_ms), 1) AS avg_forward_ms
  FROM requests WHERE status BETWEEN 200 AND 299
  GROUP BY model_id, pool'
```

Run SQL locally against the downloaded file. The HTTP endpoint accepts no
query parameters.

## Discovery and timings

For a lightweight client check, use `/llms.txt` or `/v1/capabilities`.
They report warm models, queue depth and memory estimates without loading
a worker. `last_cold_load_seconds` can be null when no measurement exists.

When a request trace is active, the gateway includes `X-Muse-Request-Id`,
`X-Muse-Cold` and `X-Muse-Load-Ms` on proxied responses. A buffered
response can include `X-Muse-Forward-Ms`. A streaming response carries
`X-Muse-Stream: true` because the final duration is unknown when headers
are sent. Use the trace for end-to-end time.

## Dashboard authentication

The dashboard HTML/CSS/JS shell (`GET /dashboard`, `/dashboard/{asset}`,
`/dashboard/themes/{theme}`) is public while telemetry is enabled. The data
and log endpoints belong to the `telemetry` auth group and require a bearer
token (`MUSE_TOKEN` or a scoped token covering `telemetry`; see
[auth](AUTH.md)). Disabling `telemetry.enabled` removes the shell and data
routes.

The read-only page polls `/status` every five seconds while visible.
Recent activity shows the last five events, newest first, in local time.
The Logs button opens a snapshot of the last 100 buffered lines. Refresh it on demand.
The dashboard keeps its bearer token in the tab's session storage. SSE log
tickets minted via `POST /v1/telemetry/logs-ticket` are bound to the
minting principal and are invalidated immediately if that token or account
is revoked.

### Themes

The page follows the system's light or dark setting. The Theme menu offers
the other themes and remembers the choice in the browser's local storage.

The page keeps content, layout and colours in separate files under
`src/muse/observability/web/`:

- `index.html` is the content. It has no styling.
- `base.css` is the layout. It names colours only through custom properties
  such as `var(--bg)` and `var(--text)`.
- `themes/<id>.css` is one theme. It sets `color-scheme` and the colour
  properties, nothing else.
- `themes.json` lists the themes in menu order.
- `app.js` is the behaviour.

To add a theme, add a file to `themes/` and an entry to `themes.json`.
`tests/observability/test_dashboard_themes.py` checks that the theme sets
exactly the properties `base.css` uses and that its text meets WCAG AA
contrast. Bundled: Dark, Light, High contrast, Solarized Dark and Light,
Dracula, Nord, Gruvbox Dark and Light, Catppuccin Mocha and Latte, Tokyo
Night, One Dark, GitHub Light and Dark, and Monokai. A few colours differ
from the original palettes where the original failed the contrast check.

For an explicitly trusted loopback-only development server, anonymous
read-only telemetry access can be enabled through `auth.anonymous_scope`
(or `anonymous:` in `tokens.yaml`):

```bash
MUSE_ANONYMOUS_SCOPE='discovery | (telemetry & GET)' muse serve --host 127.0.0.1
```

Do not grant anonymous telemetry access on a publicly reachable bind.
Request metadata, model names, resource history, and worker logs can
contain sensitive operational information. The default `auth.anonymous_scope`
remains `none`.

Relevant settings:

```yaml
telemetry:
  enabled: true
  retention_days: 7
  sample_interval_seconds: 10.0
  trace_sample_interval_seconds: 0.25
  log_buffer_kb: 64
  log_ticket_ttl_seconds: 60.0
```

The ordinary interval controls idle/background samples. While at least one
request is active, the sampler switches to `trace_sample_interval_seconds`,
then returns to the lower idle cadence automatically.

## Existing installations and historical recovery

An existing `telemetry.db` is migrated in place when the supervisor or CLI
opens it. Events written before request tracing was added remain queryable, but
their new trace fields are null. They contain useful request counts, model-load
and eviction events, forward latency, and free-VRAM samples. Cold/hot status
can sometimes be approximated by correlating a request with a nearby
`model_load`, but it cannot be made exact retroactively under concurrent load.

Outside Muse, systemd/journald or a retained `muse-serve.log` may recover HTTP
request timestamps/statuses and worker lifecycle messages. Historical GPU
memory is only available if a tool such as `nvidia-smi dmon`, DCGM, Prometheus,
or another GPU monitor was already persisting it. NVIDIA drivers do not expose
a queryable VRAM history after the fact.

For a remote node, either point the projected CLI directly at `--server` or run locally over SSH:

```bash
muse status --server http://<node>:8000
muse telemetry report --window 7d --server http://<node>:8000
muse telemetry snapshot ./snapshot.sqlite --server http://<node>:8000
```

Then copy the exported file through the deployment's normal secure channel.
