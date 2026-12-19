"""Short-lived, reusable tickets that gate the SSE log-tail endpoint.

Why a ticket at all: bearer tokens are header-only everywhere else in Muse,
but `EventSource` (the browser API behind Server-Sent Events) cannot set custom
request headers. Rather than putting a long-lived token in URLs (which land in
access logs, proxy logs, and browser history), clients exchange their Bearer
token for a short-lived random ticket via `POST /v1/telemetry/logs-ticket`,
then open `EventSource` with `?ticket=...`.

Each ticket is bound to the minting :class:`Principal` (surface-3): admission
resolves the bound principal and still enforces `principal.allows(ep)` (plus
token expiry and derived-token revocation), so a ticket can never escalate
beyond the scope or lifetime of the caller that minted it.

Stdlib only (`secrets`, `time`, `threading`): this module must stay
import-light so it can be constructed without pulling in fastapi.
"""
from __future__ import annotations

from dataclasses import dataclass, is_dataclass, replace
import math
import secrets
import threading
import time
from typing import Any

from muse.observability._lifecycle import finite_number, positive_int

DEFAULT_MAX_TICKETS = 4096


@dataclass(frozen=True)
class _TicketEntry:
    principal: Any
    expiry_mono: float


class LogTicketStore:
    """In-memory store of ticket -> bound principal + monotonic expiry.

    Uses `time.monotonic()` for the ticket's own TTL (immune to system clock
    adjustments) and wall-clock `time.time()` to check the bound principal's
    `expires_at`. Thread-safe via a single lock; lazily prunes expired entries
    on every lookup.
    """

    def __init__(
        self,
        ttl_seconds: float,
        *,
        max_tickets: int = DEFAULT_MAX_TICKETS,
    ) -> None:
        self._ttl_seconds = finite_number(
            ttl_seconds, "ttl_seconds", allow_zero=True,
        )
        self._max_tickets = positive_int(max_tickets, "max_tickets")
        self._tickets: dict[str, _TicketEntry] = {}
        self._lock = threading.Lock()

    def _prune_expired_locked(self, now: float) -> None:
        expired = [
            t for t, entry in self._tickets.items() if entry.expiry_mono <= now
        ]
        for ticket in expired:
            del self._tickets[ticket]

    def mint(self, principal: Any) -> tuple[str, int]:
        """Create a new ticket bound to ``principal``. Returns (ticket, expires_in_seconds)."""
        if principal is None:
            raise ValueError("principal is required to mint a log ticket")
        ticket = secrets.token_urlsafe(32)
        now = time.monotonic()
        expiry = now + self._ttl_seconds
        with self._lock:
            self._prune_expired_locked(now)
            while len(self._tickets) >= self._max_tickets:
                self._tickets.pop(next(iter(self._tickets)))
            self._tickets[ticket] = _TicketEntry(
                principal=principal,
                expiry_mono=expiry,
            )
        return ticket, math.ceil(self._ttl_seconds)

    def resolve(
        self,
        ticket: str | None,
        *,
        policy: Any = None,
        now: float | None = None,
    ) -> Any | None:
        """Return the bound principal iff ``ticket`` is live and its token is still active."""
        if not ticket:
            return None
        mono_now = time.monotonic()
        with self._lock:
            self._prune_expired_locked(mono_now)
            entry = self._tickets.get(ticket)
        if entry is None:
            return None

        principal = entry.principal
        kind = getattr(principal, "kind", None)
        if kind == "invalid":
            return None

        wall_now = time.time() if now is None else float(now)
        expires_at = getattr(principal, "expires_at", None)
        if expires_at is not None and wall_now >= float(expires_at):
            return None

        if policy is not None:
            source = getattr(principal, "source", None)
            auth_db = getattr(policy, "auth_db", None)
            if kind == "derived" or source in ("db", "derived"):
                if auth_db is not None and not auth_db.is_active(
                    principal.id, now=wall_now
                ):
                    return None
            elif kind == "anonymous":
                anon_scope = getattr(policy, "anonymous_scope", None)
                if anon_scope is not None:
                    if anon_scope.is_empty():
                        return None
                    if anon_scope != getattr(principal, "scope", None) and is_dataclass(principal):
                        return replace(principal, scope=anon_scope)
            elif kind == "token" and source in ("env", "config", "file"):
                tokens = getattr(policy, "tokens", ())
                principal_digest = getattr(principal, "secret_sha256", None)
                matched = None
                for spec in tokens:
                    if getattr(spec, "token_id", None) != principal.id:
                        continue
                    if principal_digest is not None:
                        spec_digest = getattr(spec, "secret_sha256", None)
                        if not isinstance(
                            spec_digest, str
                        ) or not secrets.compare_digest(
                            spec_digest.lower(), str(principal_digest).lower()
                        ):
                            continue
                    if spec.is_expired(now=wall_now):
                        continue
                    matched = spec
                if matched is None:
                    return None
                acct = getattr(matched, "account_id", None)
                if (
                    auth_db is not None
                    and acct
                    and callable(getattr(auth_db, "is_account_disabled", None))
                    and auth_db.is_account_disabled(acct)
                ):
                    return None
                if (
                    (
                        matched.scope != getattr(principal, "scope", None)
                        or matched.expires_at != getattr(principal, "expires_at", None)
                        or matched.account_id != getattr(principal, "account_id", None)
                    )
                    and is_dataclass(principal)
                ):
                    return replace(
                        principal,
                        scope=matched.scope,
                        expires_at=matched.expires_at,
                        account_id=matched.account_id,
                    )

        return principal

    def validate(self, ticket: str | None, *, policy: Any = None) -> bool:
        """True iff ``ticket`` resolves to a live principal."""
        return self.resolve(ticket, policy=policy) is not None
