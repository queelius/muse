# Muse Billing & Expiring API-Key Gateway

A minimal, standalone reference service that sits in front of a pure **Muse** server and adds:
- Expiring, revocable, modality-scoped API keys (`sk-muse-...`, SHA-256 hashed in SQLite WAL)
- Prepaid USD budgets (integer microcents, zero float drift) with hard `402 Payment Required` cutoffs
- Per-key sliding-window RPM rate limits (`429`)
- Accurate compute metering from Muse's `X-Muse-Modality`, `X-Muse-Model`, and `X-Muse-Forward-Ms` headers (never charging for cold loads or non-2xx errors)
- Strict isolation: `/v1/admin/*` and `/v1/telemetry/*` are blocked (`403`) on the tenant proxy

## Quickstart (Private Local / LAN Test)

```bash
cd examples/billing_gateway
MUSE_UPSTREAM_URL=http://127.0.0.1:8000 \
  uvicorn app:app --host 127.0.0.1 --port 8080
```

### 1. Mint a $1.00 key that expires in 24 hours
```bash
curl -s -X POST http://127.0.0.1:8080/gateway/admin/keys \
  -H "Content-Type: application/json" \
  -d '{"name": "trial-user", "budget_usd": 1.00, "expires_in_hours": 24}'
```

### 2. Call Muse through the gateway using that key
```bash
curl -i -X POST http://127.0.0.1:8080/v1/text/redact \
  -H "Authorization: Bearer sk-muse-..." \
  -H "Content-Type: application/json" \
  -d '{"text": "Email Jane Smith at jane@example.com"}'
```
Check the `X-Gateway-Cost-Usd` and `X-Gateway-Balance-Usd` response headers.

### 3. Inspect remaining balance & usage
```bash
curl -s http://127.0.0.1:8080/gateway/me -H "Authorization: Bearer sk-muse-..."
curl -s http://127.0.0.1:8080/gateway/admin/usage
```

### 4. Top up or revoke a key
```bash
curl -s -X POST http://127.0.0.1:8080/gateway/admin/keys/<key_id>/topup \
  -H "Content-Type: application/json" -d '{"amount_usd": 5.0}'
curl -s -X POST http://127.0.0.1:8080/gateway/admin/keys/<key_id>/revoke
```

## Locking Down Muse Behind This Gateway
1. To reduce first-request latency, run `muse models warmup gliner-multi-pii`
   against the Muse server. Idle timeouts and memory pressure can still unload it.
2. Mint a scoped token on Muse (`muse auth mint --name billing-gw --scope 'discovery | inference' --write`) or configure `MUSE_TOKEN`, and pass it via `MUSE_UPSTREAM_INFERENCE_TOKEN` to this gateway so only authenticated clients can call Muse directly.
3. Set `GATEWAY_ADMIN_TOKEN` before exposing the gateway beyond localhost.

## Admission and settlement

The proxy reads the configured Muse origin's `/v1/capabilities` route catalog and caches it for 30 seconds. It checks the HTTP method, canonical path and modality before dispatching. For scoped keys it also checks any supplied model against that catalog. Set `allowed_modalities` to `null` for unrestricted inference or `[]` for discovery only. The two discovery endpoints return a free projection of the same catalog. Modality and model filters run within the key scope. The projection includes model identities and route signatures and omits saved voices, operator notes and worker logistics for every tenant.

Each gateway process admits up to eight simultaneous requests with a 16 MiB body limit and a 30-second upload deadline. `create_gateway_app` accepts `max_concurrent_requests`, `max_body_bytes`, `upload_seconds` and `max_request_seconds` for deployments that need different limits. The process bound includes streaming responses.

SQLite reserves the maximum affordable charge before contacting an inference endpoint. The maximum duration is 300 seconds or the time affordable after the modality's base fee, whichever is shorter. This duration includes upstream wait and delivery. A small prepaid balance therefore gives a short upstream deadline. Concurrent requests share the remaining unreserved funds. Admitted work and RPM are coordinated across processes using the same database. After a gateway process crash its outstanding holds automatically stop reducing available credit after the configured maximum duration plus 30 seconds.

A successful buffered response uses Muse's reported forward time. If the measurement is missing, the base fee applies. Streams use the reported forward time plus time waiting for subsequent upstream chunks. Client backpressure, cold loads and queue time are excluded. Once Muse responds with successful headers, a delivery failure or client disconnect settles the base fee and measured work up to the reserved amount, including when the first downstream send fails. The usage row records the delivery status separately. An upstream rejection or a timeout before any confirmed result releases the hold without a charge. Large responses and streams settle after delivery. Their final charge appears in `/gateway/me`.

The gateway closes its upstream connection when the prepaid deadline expires. Compute cancellation inside Muse depends on the backend supporting disconnect cancellation. The ledger caps what the tenant pays. Host operators should account for backend work that continues after disconnect.
