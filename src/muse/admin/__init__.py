"""Admin REST API for runtime model control.

Mounted on the gateway under /v1/admin/*; gated by MUSE_TOKEN (or scoped tokens).
See docs/superpowers/specs/2026-04-28-admin-api-design.md for the full
wire contract; this package provides:

  - spec: the admin operation table (one row per route and CLI command)
  - manage: the plain handler function behind each row
  - routes: builds the FastAPI routes from the table
  - auth: bearer-token verification dependency for FastAPI
  - jobs: in-memory job tracker and runner with 10-minute retention
  - operations: worker orchestration (enable / disable / warmup / remove)
                via the supervisor singleton
  - client: thin Python wrapper for programmatic admin access

The admin surface is closed-by-default. Without MUSE_TOKEN (or a token covering admin) set,
all admin requests return 503 admin_disabled. With the env var set,
the request must carry Authorization: Bearer <token>.
"""
