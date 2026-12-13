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

```bash
muse telemetry status
muse telemetry summary --since 24h
muse telemetry traces --since 6h --limit 100
muse telemetry traces --model kokoro-82m --json
muse telemetry vram --since 1h
muse telemetry export trace.json --since 7d --format json
muse telemetry export trace.csv --since 7d --format csv
muse telemetry prune --older-than 14d --dry-run
muse telemetry prune --older-than 14d
```

Exports refuse to overwrite an existing path unless `--force` is supplied.

`summary` produces the cold/hot comparison table suited to a benchmark or blog
post. `traces` retains individual measurements. `vram` renders a simple
terminal graph. `export` is the safest way to move a consistent snapshot off a
running remote node without copying SQLite WAL files directly.

Summary rows sourced solely from the new request trace fields are labeled
`measured`. Pre-upgrade rows are labeled `estimated`: Muse combines recorded
legacy model-load duration with historical forward latency and parses lifecycle
eviction reasons rather than silently presenting that reconstruction as an exact
request trace. Rows spanning both pre-upgrade and post-upgrade requests in the
same window are labeled `mixed`.

## HTTP endpoints

When `telemetry.enabled` is true, check `GET /.well-known/muse.json` for
the `status` and `snapshot` links. The data routes share the
[dashboard access rules](#dashboard-authentication).

**Updating an older client?** Replace `GET /v1/telemetry/summary` with
`GET /status` for current activity or `GET /v1/telemetry/report` for
historical comparisons. The response shapes differ. The local command
`muse telemetry summary` still works.

### Available routes

- `GET /dashboard` — public, read-only HTML page. It polls `/status` and
  fetches buffered logs on demand.
- `GET /status` — current inventory and five recent events. `?recent=0`
  omits the tail. The maximum is 50. `?model=<id>` scopes `models` and
  `recent`. Pools, `loading`, `active`, `waiting` and `dropped_events`
  remain global. An unknown ID returns 404. The event tail excludes periodic
  resource samples and can lag current activity.
- `GET /snapshot.sqlite` — a [cached SQLite download](#offline-analysis)
  with the same access requirements and a fixed time window.

- `GET /v1/telemetry/series?metric=<name>&window=<seconds>` — bucketed time
  series (`request_rate`, `latency`, `vram`, `ram`, `load_evict`).
- `GET /v1/telemetry/report?window=<seconds>` — cold/hot latency, peak VRAM,
  and request-linked eviction summary grouped by request modality and model.
- `GET /v1/telemetry/traces?window=<seconds>&limit=<n>&model_id=<id>&modality=<m>`
  — newest recorded requests. Add `errors_only=true` to find recorded HTTP
  statuses of 400 or above, or `request_id=<X-Muse-Request-Id>` for an exact
  match. All filters apply before the limit. The default window is 24 hours.
  Early failures may lack a trace and a streaming response can fail after
  returning HTTP 200.
- `GET /v1/telemetry/logs?model_id=<id>&limit=50` — latest 1 to 500 buffered
  lines in chronological order. `truncated` means more buffered lines were
  available. The buffer can also age out earlier output. An empty list means
  no lines are buffered for that key. Colocated models share a worker and
  `log_key`. Treat output as sensitive, untrusted data.
- `POST /v1/telemetry/logs-ticket` — mint a short-lived ticket for browser
  `EventSource` log streaming.
- `GET /v1/telemetry/logs/{model_id}` — SSE stream of buffered + live worker
  logs (authenticated by `?ticket=` or `Authorization: Bearer`).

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

Use curl and the SQLite CLI on a trusted connection. For a gated download,
add `-H "Authorization: Bearer $MUSE_ADMIN_TOKEN"` to the curl command.

```bash
base=${MUSE_SERVER:-http://127.0.0.1:8000}
curl -fsS "$base/snapshot.sqlite" -o snapshot.sqlite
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

The dashboard shell is public while telemetry is enabled. Check
`GET /` for the dashboard URL and `auth.telemetry` for this connection.
By default the data endpoints require `admin.token`. A direct client
matching `admin.trusted_cidrs` can access them without a token. See the
[access settings](CONFIG.md#access-to-the-gateway) for the scope of that
exemption. Disabling `telemetry.enabled` also removes the shell and data
routes.

The read-only page polls `/status` every five seconds while visible.
Recent activity shows the last five events, newest first, in local time.
The Logs button opens a snapshot of the last 100 buffered lines. Refresh it on demand.
The dashboard keeps its admin token in the tab's session storage.

For an explicitly trusted development or loopback-only deployment, the token
requirement can be disabled independently of the admin API:

```yaml
telemetry:
  require_auth: false
```

or:

```bash
MUSE_TELEMETRY_REQUIRE_AUTH=false muse serve --host 127.0.0.1
```

Do not disable telemetry authentication on a publicly reachable bind. Request
metadata, model names, resource history, and worker logs can contain sensitive
operational information. The default remains `true`.

Relevant settings:

```yaml
telemetry:
  enabled: true
  require_auth: true
  retention_days: 7
  sample_interval_seconds: 10.0
  trace_sample_interval_seconds: 0.25
  log_buffer_kb: 64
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

For a remote node, prefer running the read-only CLI there and exporting:

```bash
ssh <node> 'muse telemetry status'
ssh <node> 'muse telemetry summary --since 7d'
ssh <node> 'muse telemetry export /tmp/muse-trace.json --since 7d'
```

Then copy the exported file through the deployment's normal secure channel.
