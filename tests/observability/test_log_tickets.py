"""Tests for muse.observability.log_tickets.LogTicketStore.

Stdlib-only, no fastapi. A ticket binds the minting Principal for a short,
configurable TTL; it is reusable within that window (not single-use), so
EventSource auto-reconnect works without re-minting, while still enforcing
principal expiry and derived-token revocation.
"""
from __future__ import annotations

import threading
import time

import pytest

from muse.core.auth import AuthPolicy, Principal, parse_scope
from muse.core.auth_db import AuthDB
from muse.observability.log_tickets import LogTicketStore


def _principal(
    *,
    pid: str = "tok_admin",
    name: str = "admin",
    kind: str = "token",
    scope_expr: str = "telemetry",
    expires_at: float | None = None,
) -> Principal:
    return Principal(
        id=pid,
        name=name,
        kind=kind,
        scope=parse_scope(scope_expr),
        expires_at=expires_at,
    )


def test_mint_requires_principal():
    store = LogTicketStore(60.0)
    with pytest.raises(ValueError, match="principal"):
        store.mint(None)


def test_mint_returns_nonempty_urlsafe_ticket_and_positive_expires_in():
    store = LogTicketStore(60.0)
    ticket, expires_in = store.mint(_principal())
    assert isinstance(ticket, str) and len(ticket) > 0
    assert isinstance(expires_in, int)
    assert expires_in > 0


def test_resolve_and_validate_minted_ticket():
    store = LogTicketStore(60.0)
    p = _principal(name="reader", scope_expr="GET /v1/telemetry/logs/{model}")
    ticket, _ = store.mint(p)
    assert store.resolve(ticket) == p
    assert store.validate(ticket) is True


def test_validate_unknown_empty_or_none_returns_false():
    store = LogTicketStore(60.0)
    assert store.validate("nope") is False
    assert store.validate("") is False
    assert store.validate(None) is False
    assert store.resolve("nope") is None


def test_expired_ticket_validates_false_and_is_pruned():
    store = LogTicketStore(0.0)
    ticket, _ = store.mint(_principal())
    assert store.validate(ticket) is False
    assert ticket not in store._tickets


def test_reusable_within_ttl_not_single_use():
    store = LogTicketStore(60.0)
    p = _principal()
    ticket, _ = store.mint(p)
    assert store.resolve(ticket) == p
    assert store.resolve(ticket) == p
    assert store.validate(ticket) is True


def test_validate_prunes_all_expired_tickets_not_just_the_one_checked():
    store = LogTicketStore(0.0)
    t1, _ = store.mint(_principal())
    t2, _ = store.mint(_principal())
    assert store.validate("some-other-unknown-token") is False
    assert t1 not in store._tickets
    assert t2 not in store._tickets


def test_two_mints_are_distinct():
    store = LogTicketStore(60.0)
    p = _principal()
    t1, _ = store.mint(p)
    t2, _ = store.mint(p)
    assert t1 != t2


def test_mint_capacity_evicts_oldest_ticket():
    store = LogTicketStore(60.0, max_tickets=2)
    p = _principal()
    first, _ = store.mint(p)
    second, _ = store.mint(p)
    third, _ = store.mint(p)

    assert len(store._tickets) == 2
    assert store.validate(first) is False
    assert store.validate(second) is True
    assert store.validate(third) is True


def test_expired_principal_and_revoked_derived_token_invalidate_ticket(tmp_path):
    store = LogTicketStore(60.0)
    expired = _principal(expires_at=time.time() - 5.0)
    t_exp, _ = store.mint(expired)
    assert store.resolve(t_exp) is None

    auth_db = AuthDB(tmp_path / "auth.db")
    try:
        policy = AuthPolicy(
            anonymous_scope=parse_scope("discovery"),
            auth_db=auth_db,
        )
        root = _principal(pid="tok_root", name="root", scope_expr="*")
        _, spec = auth_db.derive(root, parse_scope("telemetry"), ttl_seconds=300.0)
        derived_p = Principal(
            id=spec.token_id,
            name=spec.name,
            kind="derived",
            scope=spec.scope,
            account_id=spec.account_id,
            source="derived",
            parent_id=spec.parent_id,
            expires_at=spec.expires_at,
        )
        ticket, _ = store.mint(derived_p)
        assert store.resolve(ticket, policy=policy) == derived_p

        auth_db.revoke(spec.token_id)
        assert store.resolve(ticket, policy=policy) is None
    finally:
        auth_db.close()


def test_nonpositive_ticket_capacity_rejected():
    with pytest.raises(ValueError, match="positive"):
        LogTicketStore(60.0, max_tickets=0)


@pytest.mark.parametrize("ttl", [-1, float("nan"), float("inf"), True, "60"])
def test_invalid_ticket_ttl_rejected(ttl):
    with pytest.raises(ValueError, match="finite non-negative"):
        LogTicketStore(ttl)


@pytest.mark.parametrize("capacity", [-1, True, 1.5, "2"])
def test_invalid_ticket_capacity_type_rejected(capacity):
    with pytest.raises(ValueError, match="positive integer"):
        LogTicketStore(60.0, max_tickets=capacity)


def test_concurrent_mint_and_validate_does_not_raise():
    store = LogTicketStore(60.0)
    p = _principal()
    errors = []

    def worker():
        try:
            for _ in range(50):
                ticket, _ = store.mint(p)
                store.validate(ticket)
                store.validate("garbage")
        except Exception as exc:  # pragma: no cover - failure path
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors


def test_sub_second_ttl_reports_a_nonzero_expires_in():
    _, expires_in = LogTicketStore(0.5).mint(_principal())
    assert expires_in == 1


def test_resolve_revalidates_static_tokens_and_anonymous_scope(tmp_path):
    from muse.core.auth import TokenSpec, classify_endpoint, hash_token

    auth_db = AuthDB(tmp_path / "auth.db")
    try:
        store = LogTicketStore(60.0)
        log_ep = classify_endpoint("GET", "/v1/telemetry/logs/kokoro")

        # 1. Static token: removal, scope narrowing, and account disable invalidate/narrow ticket
        static_spec = TokenSpec(
            token_id="tok_static_1",
            name="ops-yaml",
            scope=parse_scope("telemetry"),
            secret_sha256=hash_token("secret-1"),
            source="file",
            account_id="acct_ops",
        )
        policy_full = AuthPolicy(
            anonymous_scope=parse_scope("telemetry"),
            tokens=(static_spec,),
            auth_db=auth_db,
        )
        p_static = Principal(
            id=static_spec.token_id,
            name=static_spec.name,
            kind="token",
            scope=static_spec.scope,
            account_id=static_spec.account_id,
            source="file",
        )
        t_static, _ = store.mint(p_static)
        assert store.resolve(t_static, policy=policy_full) == p_static

        # Narrowed scope in reloaded tokens.yaml -> resolved principal has narrowed scope
        narrowed_spec = TokenSpec(
            token_id="tok_static_1",
            name="ops-yaml",
            scope=parse_scope("discovery"),
            secret_sha256=hash_token("secret-1"),
            source="file",
            account_id="acct_ops",
        )
        policy_narrow = AuthPolicy(
            anonymous_scope=parse_scope("none"),
            tokens=(narrowed_spec,),
            auth_db=auth_db,
        )
        resolved_narrow = store.resolve(t_static, policy=policy_narrow)
        assert resolved_narrow is not None
        assert resolved_narrow.allows(log_ep) is False

        # Removed static token -> returns None
        policy_removed = AuthPolicy(
            anonymous_scope=parse_scope("none"),
            tokens=(),
            auth_db=auth_db,
        )
        assert store.resolve(t_static, policy=policy_removed) is None

        # Disabled account in auth.db -> returns None
        auth_db.ensure_account("acct_ops")
        auth_db.disable_account("acct_ops")
        assert store.resolve(t_static, policy=policy_full) is None

        # 2. Anonymous ticket: tightened anonymous_scope narrows or invalidates ticket
        p_anon = Principal(
            id="anonymous",
            name="anonymous",
            kind="anonymous",
            scope=parse_scope("telemetry"),
            account_id="anonymous",
        )
        t_anon, _ = store.mint(p_anon)
        assert store.resolve(t_anon, policy=policy_full) == p_anon
        policy_anon_disc = AuthPolicy(
            anonymous_scope=parse_scope("discovery"),
            auth_db=auth_db,
        )
        resolved_anon = store.resolve(t_anon, policy=policy_anon_disc)
        assert resolved_anon is not None
        assert resolved_anon.allows(log_ep) is False
        assert store.resolve(t_anon, policy=policy_removed) is None
    finally:
        auth_db.close()


def test_resolve_invalidates_rotated_static_secret_and_uses_last_unexpired_match(tmp_path):
    from muse.cli_impl.auth_routes import _principal_dict
    from muse.core.auth import TokenSpec, classify_endpoint, hash_token

    auth_db = AuthDB(tmp_path / "auth.db")
    try:
        store = LogTicketStore(60.0)
        log_ep = classify_endpoint("GET", "/v1/telemetry/logs/kokoro")

        orig_spec = TokenSpec(
            token_id="ops",
            name="ops-static",
            scope=parse_scope("telemetry"),
            secret_sha256=hash_token("secret-v1"),
            source="file",
            account_id="acct_ops",
        )
        policy_v1 = AuthPolicy(
            anonymous_scope=parse_scope("none"),
            tokens=(orig_spec,),
            auth_db=auth_db,
        )
        principal = policy_v1.authenticate("Bearer secret-v1")
        assert principal.kind == "token"
        assert principal.secret_sha256 == orig_spec.secret_sha256
        # Digest is hidden from repr() and API serialization.
        assert orig_spec.secret_sha256 not in repr(principal)
        assert "secret_sha256" not in _principal_dict(principal)

        ticket, _ = store.mint(principal)
        assert store.resolve(ticket, policy=policy_v1) == principal

        # Rotating secret on the same explicit token_id immediately invalidates the ticket.
        rotated_spec = TokenSpec(
            token_id="ops",
            name="ops-static",
            scope=parse_scope("telemetry"),
            secret_sha256=hash_token("secret-v2"),
            source="file",
            account_id="acct_ops",
        )
        policy_v2 = AuthPolicy(
            anonymous_scope=parse_scope("none"),
            tokens=(rotated_spec,),
            auth_db=auth_db,
        )
        assert store.resolve(ticket, policy=policy_v2) is None

        # Duplicate explicit id with same secret uses last-unexpired-match-wins, matching authenticate().
        dup_last = TokenSpec(
            token_id="ops",
            name="ops-narrow",
            scope=parse_scope("discovery"),
            secret_sha256=hash_token("secret-v1"),
            source="file",
            account_id="acct_ops",
            expires_at=2000.0,
        )
        policy_dup = AuthPolicy(
            anonymous_scope=parse_scope("none"),
            tokens=(orig_spec, dup_last),
            auth_db=auth_db,
        )
        auth_at_1000 = policy_dup.authenticate("Bearer secret-v1", now=1000.0)
        resolved_at_1000 = store.resolve(ticket, policy=policy_dup, now=1000.0)
        assert resolved_at_1000 is not None
        assert resolved_at_1000.scope == auth_at_1000.scope
        assert resolved_at_1000.allows(log_ep) is False

        # Once the later duplicate expires, last-unexpired-match falls back to orig_spec.
        auth_at_2500 = policy_dup.authenticate("Bearer secret-v1", now=2500.0)
        resolved_at_2500 = store.resolve(ticket, policy=policy_dup, now=2500.0)
        assert resolved_at_2500 is not None
        assert resolved_at_2500.scope == auth_at_2500.scope
        assert resolved_at_2500.allows(log_ep) is True
    finally:
        auth_db.close()
