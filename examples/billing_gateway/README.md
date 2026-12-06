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
1. Pin flagship production models in Muse so they stay warm:
   `muse models pin gliner-multi-pii --warmup`
2. Optionally set `muse config set server.inference_token "<shared-secret>"` and pass `MUSE_UPSTREAM_INFERENCE_TOKEN="<shared-secret>"` to this gateway so only the gateway (and your `admin.trusted_cidrs` LAN) can call Muse directly.
3. Set `GATEWAY_ADMIN_TOKEN` before exposing the gateway beyond localhost.
