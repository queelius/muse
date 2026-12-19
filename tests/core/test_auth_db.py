"""Tests for the durable 0600 SQLite WAL auth.db token store and account_id ownership."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
import stat
import subprocess
import sys

from fastapi.testclient import TestClient
import pytest
from typer.testing import CliRunner

from muse.cli_impl.auth_cmd import build_auth_app
from muse.core import config
from muse.core.auth import (
    AuthPolicy,
    Principal,
    classify_endpoint,
    load_policy,
    parse_scope,
    reset_policy_cache,
)
from muse.core.auth_db import (
    AccountDisabledError,
    AuthDB,
    AuthDBError,
    ROOT_ACCOUNT_ID,
    TokenConflictError,
)
from muse.observability.log_tickets import LogTicketStore


@pytest.fixture(autouse=True)
def _isolated_auth_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    for var in (
        "MUSE_TOKEN",
        "MUSE_ANONYMOUS_SCOPE",
        "MUSE_AUTH_DB",
        "MUSE_AUTH_TOKENS_FILE",
        "MUSE_CONFIG",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("MUSE_CATALOG_DIR", str(tmp_path))
    config.reset_config()
    reset_policy_cache()
    yield
    config.reset_config()
    reset_policy_cache()


def test_auth_db_module_stays_import_light():
    code = (
        "import sys; "
        "import muse.core.auth_db as db; "
        "forbidden = ['fastapi', 'starlette', 'httpx', 'torch', 'transformers', 'diffusers', 'numpy']; "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "assert not loaded, f'Forbidden imports pulled in: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_auth_db_enforces_0600_wal_and_persists_across_reload(tmp_path: Path):
    db_path = tmp_path / "private" / "auth.db"
    db = AuthDB(db_path)
    try:
        assert stat.S_IMODE(os.stat(db_path).st_mode) == 0o600

        raw_parent, parent_spec = db.issue_token(
            name="alice-main",
            scope="modality:audio/speech | batches | auth",
            account_id="acct_alice",
        )
        assert raw_parent is not None
        assert parent_spec.account_id == "acct_alice"
        assert parent_spec.source == "db"

        parent_principal = Principal(
            id=parent_spec.token_id,
            name=parent_spec.name,
            kind="token",
            scope=parent_spec.scope,
            account_id=parent_spec.account_id,
            source="db",
        )
        raw_child, child_spec = db.derive(
            parent_principal,
            parse_scope("modality:audio/speech | batches"),
            name="alice-subagent",
            ttl_seconds=1800.0,
            now=1000.0,
        )
        assert child_spec.account_id == "acct_alice"
        assert child_spec.parent_id == parent_spec.token_id

        for suffix in ("", "-wal", "-shm"):
            p = Path(f"{db_path}{suffix}")
            if p.exists():
                assert stat.S_IMODE(os.stat(p).st_mode) == 0o600
    finally:
        db.close()

    # Reopen from disk (simulates auto_reload_on_idle or full server restart).
    reopened = AuthDB(db_path)
    try:
        m_parent = reopened.match(raw_parent, now=1100.0)
        m_child = reopened.match(raw_child, now=1100.0)
        assert m_parent is not None and m_parent.token_id == parent_spec.token_id
        assert m_parent.account_id == "acct_alice"
        assert m_child is not None and m_child.token_id == child_spec.token_id
        assert m_child.account_id == "acct_alice"
        assert m_child.parent_id == parent_spec.token_id

        # Raw secrets are never stored in SQLite.
        raw_bytes = db_path.read_bytes()
        assert raw_parent.encode("utf-8") not in raw_bytes
        assert raw_child.encode("utf-8") not in raw_bytes

        # Duplicate token_id rejected cleanly.
        with pytest.raises(TokenConflictError):
            reopened.issue_token(
                name="dup",
                scope="discovery",
                token_id=parent_spec.token_id,
            )
    finally:
        reopened.close()


def test_recursive_cte_cascade_revocation_zeroes_hashes_and_blocks_rederivation(tmp_path: Path):
    db_path = tmp_path / "auth.db"
    db = AuthDB(db_path)
    try:
        raw_p, spec_p = db.issue_token(
            name="parent", scope="inference | batches | auth", account_id="acct_tree",
        )
        assert raw_p is not None
        p_parent = Principal(
            id=spec_p.token_id, name=spec_p.name, kind="token",
            scope=spec_p.scope, account_id=spec_p.account_id, source="db",
        )

        raw_c, spec_c = db.derive(p_parent, parse_scope("inference | auth"), name="child", now=100.0)
        p_child = Principal(
            id=spec_c.token_id, name=spec_c.name, kind="derived",
            scope=spec_c.scope, account_id=spec_c.account_id,
            source="derived", parent_id=spec_c.parent_id,
        )

        raw_g, spec_g = db.derive(p_child, parse_scope("modality:audio/speech"), name="grandchild", now=100.0)

        # Unrelated sibling account must survive intact.
        raw_other, spec_other = db.issue_token(
            name="bob", scope="discovery", account_id="acct_bob",
        )
        assert raw_other is not None

        revoked = db.revoke(spec_p.token_id, now=200.0)
        assert revoked[0] == spec_p.token_id
        assert set(revoked) == {spec_p.token_id, spec_c.token_id, spec_g.token_id}

        assert db.match(raw_p, now=200.0) is None
        assert db.match(raw_c, now=200.0) is None
        assert db.match(raw_g, now=200.0) is None
        assert db.is_active(spec_p.token_id, now=200.0) is False
        assert db.is_active(spec_g.token_id, now=200.0) is False
        assert db.match(raw_other, now=200.0) == spec_other

        # Revoked parent cannot mint new children.
        with pytest.raises(ValueError, match="revoked"):
            db.derive(p_parent, parse_scope("inference"), now=200.0)

        # Verify secret_sha256 was nulled on disk for all revoked rows.
        conn = sqlite3.connect(str(db_path))
        try:
            hashes = conn.execute(
                "SELECT token_id, secret_sha256 FROM tokens WHERE token_id IN (?, ?, ?)",
                (spec_p.token_id, spec_c.token_id, spec_g.token_id),
            ).fetchall()
            assert len(hashes) == 3
            assert all(h is None for _, h in hashes)
        finally:
            conn.close()
    finally:
        db.close()


def test_disable_account_cascades_to_tokens_and_sse_tickets(tmp_path: Path):
    db_path = tmp_path / "auth.db"
    db = AuthDB(db_path)
    try:
        raw_top, spec_top = db.issue_token(
            name="ops-1", scope="telemetry | auth", account_id="acct_ops",
        )
        assert raw_top is not None
        policy = AuthPolicy(anonymous_scope=parse_scope("none"), auth_db=db)
        p_top = policy.authenticate(f"Bearer {raw_top}")
        assert p_top.account_id == "acct_ops"
        assert p_top.source == "db"

        raw_sub, spec_sub = db.derive(p_top, parse_scope("telemetry"), name="ops-sub")
        p_sub = policy.authenticate(f"Bearer {raw_sub}")
        assert p_sub.account_id == "acct_ops"

        tickets = LogTicketStore(60.0)
        t_top, _ = tickets.mint(p_top)
        t_sub, _ = tickets.mint(p_sub)
        assert tickets.resolve(t_top, policy=policy) == p_top
        assert tickets.resolve(t_sub, policy=policy) == p_sub

        # Root account cannot be disabled.
        with pytest.raises(AuthDBError, match="root"):
            db.disable_account(ROOT_ACCOUNT_ID)

        revoked = db.disable_account("acct_ops")
        assert set(revoked) == {spec_top.token_id, spec_sub.token_id}
        assert policy.authenticate(f"Bearer {raw_top}").kind == "invalid"
        assert policy.authenticate(f"Bearer {raw_sub}").kind == "invalid"
        assert tickets.resolve(t_top, policy=policy) is None
        assert tickets.resolve(t_sub, policy=policy) is None

        # Issuing another token under the disabled account fails closed.
        with pytest.raises(AccountDisabledError):
            db.issue_token(name="ops-2", scope="discovery", account_id="acct_ops")
    finally:
        db.close()


def test_account_id_shares_batch_ownership_across_derived_tokens_and_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    """Parent and derived child tokens share account_id batch ownership while
    separate accounts stay isolated, and derived tokens survive policy reload."""
    from muse.cli_impl.gateway import build_gateway
    from tests.cli_impl.test_gateway_lazy import _make_state_with_director

    db = AuthDB(tmp_path / "auth.db")
    try:
        raw_alice, spec_alice = db.issue_token(
            name="alice",
            scope="modality:audio/speech | batches | auth",
            account_id="acct_alice",
        )
        raw_bob, _ = db.issue_token(
            name="bob",
            scope="modality:audio/speech | batches",
            account_id="acct_bob",
        )
        assert raw_alice is not None and raw_bob is not None
    finally:
        db.close()

    state = _make_state_with_director(acquire_port=9001)
    app = build_gateway(state=state)
    with TestClient(app) as client:
        hdr_alice = {"Authorization": f"Bearer {raw_alice}"}
        hdr_bob = {"Authorization": f"Bearer {raw_bob}"}

        # 1. Alice derives a subagent token via HTTP -> inherits account_id.
        r_derive = client.post(
            "/v1/auth/derive",
            headers=hdr_alice,
            json={"scope": "modality:audio/speech | batches", "name": "alice-sub"},
        )
        assert r_derive.status_code == 201, r_derive.text
        derived = r_derive.json()
        assert derived["account_id"] == "acct_alice"
        assert derived["parent_id"] == spec_alice.token_id
        hdr_sub = {"Authorization": f"Bearer {derived['token']}"}

        # 2. Simulate reload: drop cached policy + close cached AuthDB handles.
        reset_policy_cache()

        who_sub = client.get("/v1/auth/whoami", headers=hdr_sub)
        assert who_sub.status_code == 200
        assert who_sub.json()["principal"]["account_id"] == "acct_alice"

        # 3. Alice submits a batch; derived child can read/list it, Bob gets 404.
        r_batch = client.post(
            "/v1/batches",
            headers=hdr_alice,
            json={"steps": [{"id": "s1", "path": "/v1/audio/speech", "body": {"model": "fake-model", "input": "hi"}}]},
        )
        assert r_batch.status_code == 202, r_batch.text
        batch_id = r_batch.json()["batch_id"]

        r_sub_get = client.get(f"/v1/batches/{batch_id}", headers=hdr_sub)
        assert r_sub_get.status_code == 200
        assert r_sub_get.json()["batch_id"] == batch_id

        r_sub_list = client.get("/v1/batches", headers=hdr_sub)
        assert r_sub_list.status_code == 200
        assert any(b["batch_id"] == batch_id for b in r_sub_list.json()["data"])

        r_bob_get = client.get(f"/v1/batches/{batch_id}", headers=hdr_bob)
        assert r_bob_get.status_code == 404
        assert r_bob_get.json()["error"]["code"] == "batch_not_found"
        assert client.get("/v1/batches", headers=hdr_bob).json()["data"] == []

        # 4. Revoking Alice via HTTP cascade-revokes her derived subagent immediately.
        r_rev = client.delete(f"/v1/auth/tokens/{spec_alice.token_id}", headers=hdr_alice)
        assert r_rev.status_code == 200
        assert set(r_rev.json()["revoked_ids"]) == {spec_alice.token_id, derived["token_id"]}
        assert client.get(f"/v1/batches/{batch_id}", headers=hdr_sub).status_code == 403


def test_cli_mint_list_accounts_revoke_and_disable_account(tmp_path: Path):
    runner = CliRunner()
    app = build_auth_app()

    r_mint = runner.invoke(
        app,
        [
            "mint",
            "--name",
            "svc-a",
            "--account",
            "acct_team",
            "--scope",
            "inference | auth",
            "--ttl",
            "3600",
            "--write",
            "--json",
        ],
    )
    assert r_mint.exit_code == 0, r_mint.output
    minted = json.loads(r_mint.stdout)
    assert minted["account_id"] == "acct_team"
    assert minted["written_to"] == str(tmp_path / "auth.db")

    # List tokens (filtered by account) never leaks secret or hash.
    r_list = runner.invoke(app, ["list", "--account", "acct_team", "--json"])
    assert r_list.exit_code == 0, r_list.output
    listed = json.loads(r_list.stdout)["tokens"]
    assert [t["token_id"] for t in listed] == [minted["token_id"]]
    assert minted["token"] not in r_list.stdout
    assert "sha256:" not in r_list.stdout

    # List accounts shows acct_team with 1 active token.
    r_accts = runner.invoke(app, ["accounts", "--json"])
    assert r_accts.exit_code == 0, r_accts.output
    accts = {a["id"]: a for a in json.loads(r_accts.stdout)["accounts"]}
    assert accts["acct_team"]["active_tokens"] == 1
    assert accts["acct_team"]["disabled_at"] is None

    # Revoke via CLI invalidates token for load_policy().
    r_rev = runner.invoke(app, ["revoke", minted["token_id"], "--json"])
    assert r_rev.exit_code == 0, r_rev.output
    assert json.loads(r_rev.stdout)["revoked_ids"] == [minted["token_id"]]
    assert load_policy().authorize(
        classify_endpoint("POST", "/v1/audio/speech"), f"Bearer {minted['token']}"
    ).allowed is False

    # Mint a second token under acct_team, then disable the account via CLI.
    r_mint2 = runner.invoke(
        app,
        ["mint", "--name", "svc-b", "--account", "acct_team", "--scope", "discovery", "--write", "--json"],
    )
    assert r_mint2.exit_code == 0, r_mint2.output
    minted2 = json.loads(r_mint2.stdout)

    r_dis = runner.invoke(app, ["disable-account", "acct_team", "--json"])
    assert r_dis.exit_code == 0, r_dis.output
    assert json.loads(r_dis.stdout)["revoked_ids"] == [minted2["token_id"]]
    assert load_policy().authenticate(f"Bearer {minted2['token']}").kind == "invalid"

    # Minting again under disabled account fails with exit 2.
    r_fail = runner.invoke(
        app,
        ["mint", "--name", "svc-c", "--account", "acct_team", "--scope", "discovery", "--write"],
    )
    assert r_fail.exit_code == 2
