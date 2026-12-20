"""Unit tests for `/v1/auth/*` FastAPI routes and `muse auth` CLI commands."""
from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from muse.cli_impl.auth_cmd import build_auth_app, register_auth_commands
from muse.cli_impl.auth_routes import build_auth_router
from muse.core import config
from muse.core.auth import (
    DERIVED_PREFIX,
    TOKEN_PREFIX,
    UNIVERSAL,
    AuthPolicy,
    Principal,
    TokenSpec,
    classify_endpoint,
    endpoint_universe,
    hash_token,
    load_policy,
    parse_scope,
    reset_policy_cache,
)
from muse.core.auth_db import AuthDB


def _make_static_spec(
    raw_secret: str,
    *,
    token_id: str,
    name: str,
    scope_expr: str,
    source: str = "file",
    expires_at: float | None = None,
) -> TokenSpec:
    return TokenSpec(
        token_id=token_id,
        name=name,
        scope=parse_scope(scope_expr),
        secret_sha256=hash_token(raw_secret),
        source=source,
        expires_at=expires_at,
    )


def _make_test_app(
    policy: AuthPolicy,
    *,
    preset_principal: Principal | None = None,
) -> TestClient:
    from muse.core.auth_middleware import AuthAdmissionMiddleware

    app = FastAPI()
    if preset_principal is not None:
        @app.middleware("http")
        async def _inject_principal(request: Request, call_next):
            request.state.auth_principal = preset_principal
            return await call_next(request)
    else:
        app.add_middleware(AuthAdmissionMiddleware, policy_fn=lambda: policy)

    app.include_router(build_auth_router(policy_fn=lambda: policy))
    return TestClient(app)


@pytest.fixture
def isolated_policy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Build an isolated AuthPolicy with static universal + scoped tokens and fresh auth.db."""
    monkeypatch.setenv("MUSE_CATALOG_DIR", str(tmp_path))
    config.reset_config()

    admin_raw = "muse_test_admin_secret_0001"
    audio_raw = "muse_test_audio_secret_0002"
    image_raw = "muse_test_image_secret_0003"

    store = AuthDB(tmp_path / "auth.db")
    policy = AuthPolicy(
        anonymous_scope=parse_scope("discovery"),
        tokens=(
            _make_static_spec(
                admin_raw,
                token_id="tok_admin000001",
                name="admin",
                scope_expr="*",
                source="env",
            ),
            _make_static_spec(
                audio_raw,
                token_id="tok_audio000002",
                name="audio-bot",
                scope_expr="modality:audio/* | auth",
                source="file",
            ),
            _make_static_spec(
                image_raw,
                token_id="tok_image000003",
                name="image-bot",
                scope_expr="modality:image/* | auth",
                source="file",
            ),
        ),
        named_sets={
            "tts_only": parse_scope("POST /v1/audio/speech"),
            "readonly_discovery": parse_scope("discovery & GET"),
        },
        auth_db=store,
    )
    yield {
        "policy": policy,
        "client": _make_test_app(policy),
        "admin_raw": admin_raw,
        "audio_raw": audio_raw,
        "image_raw": image_raw,
        "store": store,
    }
    store.close()


def _bearer(secret: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {secret}"}


# ---------------------------------------------------------------------------
# GET /v1/auth/whoami
# ---------------------------------------------------------------------------


class TestAuthWhoami:
    def test_whoami_universal_token(self, isolated_policy) -> None:
        client = isolated_policy["client"]
        resp = client.get("/v1/auth/whoami", headers=_bearer(isolated_policy["admin_raw"]))
        assert resp.status_code == 200
        body = resp.json()
        assert body["object"] == "auth.whoami"
        assert body["universal"] is True
        assert body["principal"] == {
            "id": "tok_admin000001",
            "account_id": "tok_admin000001",
            "name": "admin",
            "kind": "token",
            "scope": "*",
            "parent_id": None,
            "expires_at": None,
        }
        assert set(body["groups"]) == {
            "admin",
            "auth",
            "discovery",
            "inference",
            "batches",
            "telemetry",
        }
        assert "audio/speech" in body["modalities"]
        assert len(body["endpoints"]) == len(endpoint_universe())
        # Must never leak secrets or hashes
        raw_text = resp.text
        assert isolated_policy["admin_raw"] not in raw_text
        assert "sha256:" not in raw_text

    def test_derive_refuses_an_oversized_scope_before_parsing(self, isolated_policy) -> None:
        from muse.core.auth import MAX_REQUEST_SCOPE_CHARS

        client = isolated_policy["client"]
        headers = _bearer(isolated_policy["admin_raw"])
        atom = "/v1/audio/speech/voices/" + "*a" * 100
        too_long = " | ".join([atom] * (MAX_REQUEST_SCOPE_CHARS // len(atom) + 1))
        for scope in (too_long, too_long.split(" | ")):
            resp = client.post("/v1/auth/derive", headers=headers, json={"scope": scope})
            assert resp.status_code == 400
            assert resp.json()["error"]["code"] == "invalid_scope"
            assert str(MAX_REQUEST_SCOPE_CHARS) in resp.json()["error"]["message"]
        # Every route of U spelled out fits comfortably.
        everything = " | ".join(f"{ep.method} {ep.path}" for ep in endpoint_universe())
        assert len(everything) < MAX_REQUEST_SCOPE_CHARS
        resp = client.post("/v1/auth/derive", headers=headers, json={"scope": everything})
        assert resp.status_code == 201

    def test_whoami_scoped_token(self, isolated_policy) -> None:
        client = isolated_policy["client"]
        resp = client.get("/v1/auth/whoami", headers=_bearer(isolated_policy["audio_raw"]))
        assert resp.status_code == 200
        body = resp.json()
        assert body["object"] == "auth.whoami"
        assert body["universal"] is False
        assert body["principal"]["id"] == "tok_audio000002"
        assert body["principal"]["name"] == "audio-bot"
        assert body["principal"]["kind"] == "token"
        assert body["principal"]["scope"] == "modality:audio/* | auth"
        assert body["groups"] == ["auth", "inference"]
        assert body["modalities"]
        assert all(m.startswith("audio/") for m in body["modalities"])
        assert all(
            ep["modality"].startswith("audio/")
            for ep in body["endpoints"]
            if ep["group"] == "inference"
        )
        assert isolated_policy["audio_raw"] not in resp.text

    def test_whoami_anonymous(self, isolated_policy) -> None:
        client = isolated_policy["client"]
        resp = client.get("/v1/auth/whoami")
        assert resp.status_code == 200
        body = resp.json()
        assert body["object"] == "auth.whoami"
        assert body["universal"] is False
        assert body["principal"]["id"] == "anonymous"
        assert body["principal"]["kind"] == "anonymous"
        assert body["groups"] == ["discovery"]
        assert body["modalities"] == []
        assert all(ep["group"] == "discovery" for ep in body["endpoints"])

    def test_whoami_invalid_token_returns_403(self, isolated_policy) -> None:
        client = isolated_policy["client"]
        resp = client.get("/v1/auth/whoami", headers=_bearer("muse_totally_bogus"))
        assert resp.status_code == 403
        err = resp.json()["error"]
        assert err["code"] == "invalid_token"
        assert err["type"] == "invalid_request_error"
        assert "muse_totally_bogus" not in resp.text

    def test_whoami_reuses_gateway_state_principal(self, isolated_policy) -> None:
        preset = Principal(
            id="trusted-lan",
            name="trusted-lan",
            kind="trusted",
            scope=UNIVERSAL,
        )
        client = _make_test_app(isolated_policy["policy"], preset_principal=preset)
        resp = client.get("/v1/auth/whoami")
        assert resp.status_code == 200
        body = resp.json()
        assert body["principal"]["kind"] == "trusted"
        assert body["principal"]["id"] == "trusted-lan"
        assert body["universal"] is True


# ---------------------------------------------------------------------------
# POST /v1/auth/derive
# ---------------------------------------------------------------------------


class TestAuthDerive:
    def test_derive_bounds_and_sanitises_the_name(self, isolated_policy) -> None:
        client = isolated_policy["client"]
        headers = _bearer(isolated_policy["admin_raw"])
        for name in ("n" * 129, "tab\tname", "esc\x1b[31m"):
            resp = client.post(
                "/v1/auth/derive", headers=headers,
                json={"scope": "discovery", "name": name},
            )
            assert resp.status_code == 422, name
        ok = client.post(
            "/v1/auth/derive", headers=headers,
            json={"scope": "discovery", "name": "n" * 128},
        )
        assert ok.status_code == 201, ok.text

    def test_derive_from_universal_and_use_child(self, isolated_policy) -> None:
        client = isolated_policy["client"]
        resp = client.post(
            "/v1/auth/derive",
            headers=_bearer(isolated_policy["admin_raw"]),
            json={
                "scope": "tts_only",
                "name": "tts-worker",
                "ttl_seconds": 1200,
            },
        )
        assert resp.status_code == 201
        body = resp.json()
        assert body["object"] == "auth.token.derived"
        assert body["token"].startswith(DERIVED_PREFIX)
        assert body["token_id"].startswith("tok_")
        assert body["name"] == "tts-worker"
        assert body["scope"] == "POST /v1/audio/speech"
        assert body["parent_id"] == "tok_admin000001"
        assert body["expires_at"] > time.time()
        assert body["endpoints_count"] == 1

        # Verify derived token authenticates on whoami
        who = client.get("/v1/auth/whoami", headers=_bearer(body["token"]))
        assert who.status_code == 200
        who_body = who.json()
        assert who_body["principal"]["id"] == body["token_id"]
        assert who_body["principal"]["kind"] == "derived"
        assert who_body["principal"]["parent_id"] == "tok_admin000001"
        assert who_body["principal"]["expires_at"] == body["expires_at"]
        assert who_body["universal"] is False
        assert who_body["modalities"] == ["audio/speech"]
        assert len(who_body["endpoints"]) == 1
        assert body["token"] not in who.text

    def test_derive_monotonic_intersection_prevents_escalation(self, isolated_policy) -> None:
        client = isolated_policy["client"]
        # audio-bot requests "*" (universal) — effective scope MUST stay bounded by audio/*
        resp = client.post(
            "/v1/auth/derive",
            headers=_bearer(isolated_policy["audio_raw"]),
            json={"scope": "*", "name": "attempted-escalation"},
        )
        assert resp.status_code == 201
        body = resp.json()
        assert body["scope"] == "modality:audio/* | auth"
        who = client.get("/v1/auth/whoami", headers=_bearer(body["token"])).json()
        assert who["universal"] is False
        assert all(m.startswith("audio/") for m in who["modalities"])

        # audio-bot requests audio/speech | admin — effective scope intersects to audio/speech only
        resp2 = client.post(
            "/v1/auth/derive",
            headers=_bearer(isolated_policy["audio_raw"]),
            json={"scope": ["modality:audio/speech", "admin"]},
        )
        assert resp2.status_code == 201
        body2 = resp2.json()
        who2 = client.get("/v1/auth/whoami", headers=_bearer(body2["token"])).json()
        assert who2["modalities"] == ["audio/speech"]
        assert "admin" not in who2["groups"]

        # Child token without `auth` scope cannot derive further (enforced at admission).
        resp3 = client.post(
            "/v1/auth/derive",
            headers=_bearer(body2["token"]),
            json={"scope": "modality:audio/speech"},
        )
        assert resp3.status_code == 403
        assert resp3.json()["error"]["code"] == "insufficient_scope"

    def test_derive_empty_intersection_returns_400(self, isolated_policy) -> None:
        client = isolated_policy["client"]
        resp = client.post(
            "/v1/auth/derive",
            headers=_bearer(isolated_policy["audio_raw"]),
            json={"scope": "admin"},
        )
        assert resp.status_code == 400
        err = resp.json()["error"]
        assert err["code"] == "empty_scope"
        assert err["type"] == "invalid_request_error"

    def test_derive_invalid_syntax_returns_400(self, isolated_policy) -> None:
        client = isolated_policy["client"]
        resp = client.post(
            "/v1/auth/derive",
            headers=_bearer(isolated_policy["admin_raw"]),
            json={"scope": "not_a_real_atom | ("},
        )
        assert resp.status_code == 400
        err = resp.json()["error"]
        assert err["code"] == "invalid_scope"

    def test_derive_anonymous_401_and_invalid_403(self, isolated_policy) -> None:
        client = isolated_policy["client"]
        anon = client.post("/v1/auth/derive", json={"scope": "discovery"})
        assert anon.status_code == 401
        assert anon.json()["error"]["code"] == "missing_token"

        bad = client.post(
            "/v1/auth/derive",
            headers=_bearer("muse_wrong"),
            json={"scope": "discovery"},
        )
        assert bad.status_code == 403
        assert bad.json()["error"]["code"] == "invalid_token"

    @pytest.mark.parametrize("bad_ttl", [0, -10, 86400.1, 100000])
    def test_derive_ttl_bounds_validation(self, isolated_policy, bad_ttl: float) -> None:
        client = isolated_policy["client"]
        resp = client.post(
            "/v1/auth/derive",
            headers=_bearer(isolated_policy["admin_raw"]),
            json={"scope": "discovery", "ttl_seconds": bad_ttl},
        )
        assert resp.status_code == 422

    def test_derive_caps_expiry_by_parent_expiry(self, isolated_policy) -> None:
        client = isolated_policy["client"]
        # Parent derived token with short TTL (60s)
        parent = client.post(
            "/v1/auth/derive",
            headers=_bearer(isolated_policy["audio_raw"]),
            json={"scope": "modality:audio/* | auth", "name": "short-parent", "ttl_seconds": 60},
        )
        assert parent.status_code == 201
        parent_body = parent.json()

        # Child requests 3600s, must be capped at parent's expires_at
        child = client.post(
            "/v1/auth/derive",
            headers=_bearer(parent_body["token"]),
            json={"scope": "POST /v1/audio/speech", "name": "long-child", "ttl_seconds": 3600},
        )
        assert child.status_code == 201
        child_body = child.json()
        assert child_body["parent_id"] == parent_body["token_id"]
        assert child_body["expires_at"] <= parent_body["expires_at"] + 1e-6


# ---------------------------------------------------------------------------
# GET /v1/auth/tokens
# ---------------------------------------------------------------------------


class TestAuthListTokens:
    def test_list_tokens_visibility_universal_vs_scoped(self, isolated_policy) -> None:
        client = isolated_policy["client"]
        # Audio derives a child + grandchild; image derives a child
        a_child = client.post(
            "/v1/auth/derive",
            headers=_bearer(isolated_policy["audio_raw"]),
            json={"scope": "modality:audio/speech | auth", "name": "audio-child"},
        ).json()
        a_grand = client.post(
            "/v1/auth/derive",
            headers=_bearer(a_child["token"]),
            json={"scope": "POST /v1/audio/speech", "name": "audio-grand"},
        ).json()
        i_child = client.post(
            "/v1/auth/derive",
            headers=_bearer(isolated_policy["image_raw"]),
            json={"scope": "modality:image/generation", "name": "image-child"},
        ).json()

        # Universal admin sees ALL static + ALL derived
        admin_resp = client.get(
            "/v1/auth/tokens", headers=_bearer(isolated_policy["admin_raw"])
        )
        assert admin_resp.status_code == 200
        admin_data = admin_resp.json()
        assert admin_data["object"] == "list"
        admin_ids = {item["token_id"] for item in admin_data["data"]}
        assert admin_ids == {
            "tok_admin000001",
            "tok_audio000002",
            "tok_image000003",
            a_child["token_id"],
            a_grand["token_id"],
            i_child["token_id"],
        }
        # Never expose secrets or hashes
        for item in admin_data["data"]:
            assert set(item.keys()) == {
                "token_id",
                "account_id",
                "name",
                "scope",
                "source",
                "parent_id",
                "created_at",
                "expires_at",
            }
        assert "sha256:" not in admin_resp.text
        assert a_child["token"] not in admin_resp.text
        assert isolated_policy["admin_raw"] not in admin_resp.text

        # Audio static caller sees itself + audio-child + audio-grand (NOT admin, image, image-child)
        audio_resp = client.get(
            "/v1/auth/tokens", headers=_bearer(isolated_policy["audio_raw"])
        )
        assert audio_resp.status_code == 200
        audio_ids = {item["token_id"] for item in audio_resp.json()["data"]}
        assert audio_ids == {
            "tok_audio000002",
            a_child["token_id"],
            a_grand["token_id"],
        }

        # Derived child sees itself + grandchild only
        child_resp = client.get("/v1/auth/tokens", headers=_bearer(a_child["token"]))
        assert child_resp.status_code == 200
        child_ids = {item["token_id"] for item in child_resp.json()["data"]}
        assert child_ids == {a_child["token_id"], a_grand["token_id"]}

        # Anonymous -> 401, invalid -> 403
        assert client.get("/v1/auth/tokens").status_code == 401
        assert (
            client.get("/v1/auth/tokens", headers=_bearer("muse_nope")).status_code
            == 403
        )


# ---------------------------------------------------------------------------
# DELETE /v1/auth/tokens/{token_id}
# ---------------------------------------------------------------------------


class TestAuthRevokeToken:
    def test_revoke_cascades_and_enforces_ownership(self, isolated_policy) -> None:
        client = isolated_policy["client"]
        child = client.post(
            "/v1/auth/derive",
            headers=_bearer(isolated_policy["audio_raw"]),
            json={"scope": "modality:audio/speech | auth", "name": "child"},
        ).json()
        grandchild = client.post(
            "/v1/auth/derive",
            headers=_bearer(child["token"]),
            json={"scope": "POST /v1/audio/speech", "name": "grandchild"},
        ).json()

        # Non-owner (image-bot) cannot revoke audio-bot's child -> 403
        denied = client.delete(
            f"/v1/auth/tokens/{child['token_id']}",
            headers=_bearer(isolated_policy["image_raw"]),
        )
        assert denied.status_code == 403
        assert denied.json()["error"]["code"] == "insufficient_scope"
        # Child still works
        assert client.get("/v1/auth/whoami", headers=_bearer(child["token"])).status_code == 200

        # Owner revoking child cascades to grandchild
        revoked = client.delete(
            f"/v1/auth/tokens/{child['token_id']}",
            headers=_bearer(isolated_policy["audio_raw"]),
        )
        assert revoked.status_code == 200
        rbody = revoked.json()
        assert rbody["object"] == "auth.token.revoked"
        assert rbody["token_id"] == child["token_id"]
        assert rbody["revoked"] is True
        assert set(rbody["revoked_ids"]) == {child["token_id"], grandchild["token_id"]}

        # Both tokens are immediately invalid
        assert client.get("/v1/auth/whoami", headers=_bearer(child["token"])).status_code == 403
        assert (
            client.get("/v1/auth/whoami", headers=_bearer(grandchild["token"])).status_code
            == 403
        )

        # Revoking again -> 404
        again = client.delete(
            f"/v1/auth/tokens/{child['token_id']}",
            headers=_bearer(isolated_policy["audio_raw"]),
        )
        assert again.status_code == 404
        assert again.json()["error"]["code"] == "token_not_found"

    def test_revoke_self_and_admin_override(self, isolated_policy) -> None:
        client = isolated_policy["client"]
        # Self-revocation
        self_tok = client.post(
            "/v1/auth/derive",
            headers=_bearer(isolated_policy["audio_raw"]),
            json={"scope": "modality:audio/speech | auth", "name": "ephemeral"},
        ).json()
        r_self = client.delete(
            f"/v1/auth/tokens/{self_tok['token_id']}",
            headers=_bearer(self_tok["token"]),
        )
        assert r_self.status_code == 200
        assert r_self.json()["revoked_ids"] == [self_tok["token_id"]]
        assert (
            client.get("/v1/auth/whoami", headers=_bearer(self_tok["token"])).status_code
            == 403
        )

        # Universal admin can revoke any owner's derived token
        other_tok = client.post(
            "/v1/auth/derive",
            headers=_bearer(isolated_policy["image_raw"]),
            json={"scope": "modality:image/generation", "name": "img-temp"},
        ).json()
        r_admin = client.delete(
            f"/v1/auth/tokens/{other_tok['token_id']}",
            headers=_bearer(isolated_policy["admin_raw"]),
        )
        assert r_admin.status_code == 200
        assert r_admin.json()["revoked"] is True

    def test_revoke_static_400_and_missing_404_and_auth_errors(self, isolated_policy) -> None:
        client = isolated_policy["client"]
        # Static token -> 400 static_token
        r_static = client.delete(
            "/v1/auth/tokens/tok_audio000002",
            headers=_bearer(isolated_policy["admin_raw"]),
        )
        assert r_static.status_code == 400
        assert r_static.json()["error"]["code"] == "static_token"

        # Unknown token -> 404 token_not_found
        r_missing = client.delete(
            "/v1/auth/tokens/tok_doesnotexist",
            headers=_bearer(isolated_policy["admin_raw"]),
        )
        assert r_missing.status_code == 404
        assert r_missing.json()["error"]["code"] == "token_not_found"

        # Anonymous -> 401, invalid -> 403
        assert client.delete("/v1/auth/tokens/tok_anything").status_code == 401
        assert (
            client.delete(
                "/v1/auth/tokens/tok_anything", headers=_bearer("muse_invalid")
            ).status_code
            == 403
        )


# ---------------------------------------------------------------------------
# `muse auth` CLI commands
# ---------------------------------------------------------------------------


@pytest.fixture
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point catalog dir to tmp_path and clear auth env vars."""
    for var in (
        "MUSE_TOKEN",
        "MUSE_ANONYMOUS_SCOPE",
        "MUSE_AUTH_DB",
        "MUSE_AUTH_TOKENS_FILE",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("MUSE_CATALOG_DIR", str(tmp_path))
    config.reset_config()
    reset_policy_cache()
    yield tmp_path
    config.reset_config()
    reset_policy_cache()


class TestAuthCli:
    def test_explain_text_json_and_syntax_error(self, isolated_env: Path) -> None:
        runner = CliRunner()
        app = build_auth_app()

        # JSON output
        res = runner.invoke(app, ["explain", "modality:audio/speech | discovery", "--json"])
        assert res.exit_code == 0, res.output
        data = json.loads(res.stdout)
        assert set(data.keys()) == {
            "expression",
            "canonical",
            "empty",
            "universal",
            "count",
            "groups",
            "modalities",
            "endpoints",
        }
        assert data["empty"] is False
        assert data["universal"] is False
        assert data["groups"] == ["discovery", "inference"]
        assert data["modalities"] == ["audio/speech"]
        assert data["count"] == len(data["endpoints"])
        assert data["count"] > 0

        # Human output
        res_txt = runner.invoke(app, ["explain", "discovery"])
        assert res_txt.exit_code == 0, res_txt.output
        assert "discovery" in res_txt.stdout
        assert "/health" in res_txt.stdout

        # Universal expression
        res_univ = runner.invoke(app, ["explain", "*", "--json"])
        assert res_univ.exit_code == 0
        assert json.loads(res_univ.stdout)["universal"] is True

        # Syntax error -> exit 2
        res_bad = runner.invoke(app, ["explain", "unknown_group_xyz"])
        assert res_bad.exit_code == 2

    def test_explain_uses_named_sets_from_tokens_yaml(self, isolated_env: Path) -> None:
        tokens_yaml = isolated_env / "tokens.yaml"
        tokens_yaml.write_text(
            yaml.safe_dump({"sets": {"voice_ro": "modality:audio/speech & GET"}}),
            encoding="utf-8",
        )
        reset_policy_cache()

        runner = CliRunner()
        app = build_auth_app()
        res = runner.invoke(app, ["explain", "voice_ro", "--json"])
        assert res.exit_code == 0, res.output
        data = json.loads(res.stdout)
        assert data["count"] >= 1
        assert all(ep["method"] == "GET" for ep in data["endpoints"])
        assert data["modalities"] == ["audio/speech"]

    def test_check_allowed_denied_json_and_syntax_error(self, isolated_env: Path) -> None:
        runner = CliRunner()
        app = build_auth_app()

        # Allowed -> exit 0
        ok = runner.invoke(app, ["check", "modality:audio/*", "POST", "/v1/audio/speech"])
        assert ok.exit_code == 0
        assert "ALLOWED" in ok.stdout

        # Denied -> exit 1
        denied = runner.invoke(
            app, ["check", "modality:audio/*", "POST", "/v1/admin/jobs", "--json"]
        )
        assert denied.exit_code == 1
        payload = json.loads(denied.stdout)
        assert payload["allowed"] is False
        assert payload["endpoint"]["group"] == "admin"

        # Syntax error -> exit 2
        bad = runner.invoke(app, ["check", "bogus_atom", "GET", "/health"])
        assert bad.exit_code == 2

    def test_mint_dry_and_write_0600(self, isolated_env: Path) -> None:
        runner = CliRunner()
        app = build_auth_app()

        # Without --write: outputs token + sha256, does not create tokens.yaml
        dry = runner.invoke(
            app, ["mint", "--name", "ci-bot", "--scope", "modality:audio/*", "--json"]
        )
        assert dry.exit_code == 0, dry.output
        dry_data = json.loads(dry.stdout)
        assert dry_data["name"] == "ci-bot"
        assert dry_data["scope"] == "modality:audio/*"
        assert dry_data["token"].startswith(TOKEN_PREFIX)
        assert dry_data["sha256"] == hash_token(dry_data["token"])
        assert dry_data["written_to"] is None
        assert not (isolated_env / "tokens.yaml").exists()

        # With --write: persists atomically with mode 0600 (never raw secret)
        custom_file = isolated_env / "sub" / "tokens.yaml"
        written = runner.invoke(
            app,
            [
                "mint",
                "--name",
                "voice-svc",
                "--scope",
                "modality:audio/speech",
                "--write",
                "--file",
                str(custom_file),
                "--json",
            ],
        )
        assert written.exit_code == 0, written.output
        w_data = json.loads(written.stdout)
        assert w_data["written_to"] == str(custom_file)
        assert custom_file.is_file()
        file_mode = stat.S_IMODE(os.stat(custom_file).st_mode)
        assert file_mode == 0o600

        raw_yaml = custom_file.read_text(encoding="utf-8")
        assert w_data["token"] not in raw_yaml
        assert w_data["sha256"] in raw_yaml
        parsed_yaml = yaml.safe_load(raw_yaml)
        assert parsed_yaml["tokens"][0]["name"] == "voice-svc"
        assert parsed_yaml["tokens"][0]["sha256"] == w_data["sha256"]

        # Empty scope fails with exit 2 unless --allow-empty
        empty_fail = runner.invoke(
            app, ["mint", "--name", "zero", "--scope", "admin & discovery"]
        )
        assert empty_fail.exit_code == 2

        empty_ok = runner.invoke(
            app,
            ["mint", "--name", "zero", "--scope", "admin & discovery", "--allow-empty", "--json"],
        )
        assert empty_ok.exit_code == 0

        # Invalid syntax -> exit 2
        bad_syntax = runner.invoke(
            app, ["mint", "--name", "bad", "--scope", "unknown_atom"]
        )
        assert bad_syntax.exit_code == 2

    def test_mint_written_token_authenticates_via_load_policy(
        self, isolated_env: Path
    ) -> None:
        runner = CliRunner()
        app = build_auth_app()
        res = runner.invoke(
            app,
            [
                "mint",
                "--name",
                "speech-client",
                "--account",
                "acct_speech",
                "--scope",
                "POST /v1/audio/speech",
                "--write",
                "--json",
            ],
        )
        assert res.exit_code == 0, res.output
        minted = json.loads(res.stdout)
        db_path = isolated_env / "auth.db"
        assert minted["written_to"] == str(db_path)
        assert minted["account_id"] == "acct_speech"
        assert stat.S_IMODE(os.stat(db_path).st_mode) == 0o600

        policy = load_policy()
        decision_ok = policy.authorize(
            classify_endpoint("POST", "/v1/audio/speech"),
            f"Bearer {minted['token']}",
        )
        assert decision_ok.allowed is True
        assert decision_ok.principal.name == "speech-client"
        assert decision_ok.principal.account_id == "acct_speech"

        decision_no = policy.authorize(
            classify_endpoint("GET", "/v1/admin/jobs"),
            f"Bearer {minted['token']}",
        )
        assert decision_no.allowed is False
        assert decision_no.status == 403

    def test_policy_command_never_leaks_secrets_or_hashes(
        self, isolated_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        secret = "muse_super_secret_admin_token_xyz"
        monkeypatch.setenv("MUSE_TOKEN", secret)
        config.reset_config()

        tokens_yaml = isolated_env / "tokens.yaml"
        file_secret = "muse_file_secret_abc"
        file_hash = hash_token(file_secret)
        tokens_yaml.write_text(
            yaml.safe_dump(
                {
                    "anonymous": "discovery",
                    "trusted": "*",
                    "sets": {"audio_all": "modality:audio/*"},
                    "tokens": [
                        {"name": "tts-bot", "sha256": file_hash, "scope": "audio_all"}
                    ],
                }
            ),
            encoding="utf-8",
        )
        reset_policy_cache()

        runner = CliRunner()
        app = build_auth_app()

        res_json = runner.invoke(app, ["policy", "--json"])
        assert res_json.exit_code == 0, res_json.output
        data = json.loads(res_json.stdout)
        assert data["anonymous"] == "discovery"
        assert data["named_sets"] == {"audio_all": "modality:audio/*"}
        names = [t["name"] for t in data["tokens"]]
        assert "token" in names
        assert "tts-bot" in names
        assert secret not in res_json.stdout
        assert file_secret not in res_json.stdout
        assert file_hash not in res_json.stdout
        assert "sha256:" not in res_json.stdout

        res_text = runner.invoke(app, ["policy"])
        assert res_text.exit_code == 0, res_text.output
        assert "Anonymous:" in res_text.stdout
        assert "audio_all" in res_text.stdout
        assert "tts-bot" in res_text.stdout
        assert secret not in res_text.stdout
        assert file_hash not in res_text.stdout

    def test_register_auth_commands_mounts_on_existing_typer(self) -> None:
        import typer

        parent = typer.Typer()
        register_auth_commands(parent)
        runner = CliRunner()
        res = runner.invoke(parent, ["--help"])
        assert res.exit_code == 0
        for name in ("explain", "check", "mint", "policy"):
            assert name in res.stdout


class TestGatewayAuthAlgebraIntegration:
    def test_scoped_token_filters_discovery_guards_batches_and_isolates_batches(
        self, isolated_env: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from muse.cli_impl.gateway import build_gateway
        from muse.core.auth import generate_token
        from tests.cli_impl.test_gateway_lazy import _make_state_with_director

        admin_tok = generate_token()
        tok_a = generate_token()
        tok_b = generate_token()
        tokens_yaml = isolated_env / "tokens.yaml"
        tokens_yaml.write_text(
            yaml.safe_dump({
                "anonymous": "discovery",
                "trusted": "*",
                "tokens": [
                    {"name": "root", "sha256": hash_token(admin_tok), "scope": "*"},
                    {"name": "voice-a", "sha256": hash_token(tok_a), "scope": "modality:audio/speech | batches"},
                    {"name": "voice-b", "sha256": hash_token(tok_b), "scope": "modality:audio/speech | batches"},
                ],
            }),
            encoding="utf-8",
        )
        reset_policy_cache()

        state = _make_state_with_director(acquire_port=9001)
        app = build_gateway(state=state)
        with TestClient(app) as client:
            hdr_a = {"Authorization": f"Bearer {tok_a}"}
            hdr_b = {"Authorization": f"Bearer {tok_b}"}
            hdr_root = {"Authorization": f"Bearer {admin_tok}"}

            # 1. Scoped discovery: voice-a sees ONLY audio/speech in /v1/capabilities and /llms.txt
            caps_a = client.get("/v1/capabilities", headers=hdr_a).json()
            assert [m["modality"] for m in caps_a["modalities"]] == ["audio/speech"]
            assert caps_a["server"]["auth"]["principal"] == "voice-a"
            assert "telemetry_report" not in caps_a["server"]["links"]
            assert "batches" in caps_a["server"]["links"]

            # 2. Scoped /v1/auth/whoami works even without `auth` in token scope
            who = client.get("/v1/auth/whoami", headers=hdr_a)
            assert who.status_code == 200
            assert who.json()["principal"]["name"] == "voice-a"
            assert who.json()["modalities"] == ["audio/speech"]

            # 3. Scoped /v1/batches rejects steps outside S(voice-a) upfront (no privilege escalation)
            denied = client.post(
                "/v1/batches",
                headers=hdr_a,
                json={"steps": [{"id": "s1", "path": "/v1/audio/transcriptions", "body": {"model": "whisper-base"}}]},
            )
            assert denied.status_code == 403
            assert denied.json()["error"]["code"] == "insufficient_scope"

            # 4. Allowed /v1/batches creates a batch owned by voice-a; voice-b cannot see/cancel it; root can!
            ok = client.post(
                "/v1/batches",
                headers=hdr_a,
                json={"steps": [{"id": "v1", "method": "GET", "path": "/v1/audio/speech/voices"}]},
            )
            assert ok.status_code == 202, ok.text
            batch_id = ok.json()["batch_id"]
            assert client.get(f"/v1/batches/{batch_id}", headers=hdr_a).status_code == 200
            assert client.get(f"/v1/batches/{batch_id}", headers=hdr_b).status_code == 404
            assert client.delete(f"/v1/batches/{batch_id}", headers=hdr_b).status_code == 404
            assert client.get(f"/v1/batches/{batch_id}", headers=hdr_root).status_code == 200

            # 5. Attenuation via POST /v1/auth/derive + cascading revocation on gateway
            derived = client.post(
                "/v1/auth/derive",
                headers=hdr_root,
                json={"name": "ephemeral-telemetry", "scope": "telemetry", "ttl_seconds": 300},
            )
            assert derived.status_code == 201, derived.text
            child_tok = derived.json()["token"]
            child_id = derived.json()["token_id"]
            hdr_child = {"Authorization": f"Bearer {child_tok}"}
            assert client.get("/v1/auth/whoami", headers=hdr_child).json()["groups"] == ["telemetry"]
            # Telemetry-only child cannot hit admin
            assert client.get("/v1/admin/jobs", headers=hdr_child).status_code == 403
            # Revoke child -> immediately invalid
            assert client.delete(f"/v1/auth/tokens/{child_id}", headers=hdr_root).status_code == 200
            assert client.get("/v1/auth/whoami", headers=hdr_child).status_code == 403


# ---------------------------------------------------------------------------
# Lazy-import hygiene
# ---------------------------------------------------------------------------


def test_auth_cmd_lazy_import_hygiene() -> None:
    """Importing muse.cli_impl.auth_cmd must NOT import fastapi, httpx, or torch."""
    code = (
        "import sys; "
        "import muse.cli_impl.auth_cmd; "
        "banned = [m for m in ('fastapi', 'httpx', 'torch') if m in sys.modules]; "
        "assert not banned, f'banned modules imported: {banned}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


# ---------------------------------------------------------------------------
# Security & edge-case regressions (Blocker 4, #98 W2, W1, W5)
# ---------------------------------------------------------------------------


class TestAuthSecurityRegressions:
    @pytest.mark.parametrize(
        "pathological_scope",
        [
            "(" * 2000 + "*" + ")" * 2000,
            "~" * 2000 + "discovery",
            " | ".join(["GET"] * 1200),
            " - ".join(["GET"] * 600),
        ],
    )
    def test_deep_and_wide_scopes_raise_syntax_error_not_recursion_error(
        self,
        isolated_policy,
        pathological_scope: str,
    ) -> None:
        from muse.core.auth import ScopeSyntaxError

        with pytest.raises(ScopeSyntaxError):
            parse_scope(pathological_scope)

        client = isolated_policy["client"]
        resp = client.post(
            "/v1/auth/derive",
            headers=_bearer(isolated_policy["admin_raw"]),
            json={"scope": pathological_scope},
        )
        assert resp.status_code == 400
        assert resp.json()["error"]["code"] == "invalid_scope"

    def test_derive_maps_disabled_account_and_revoked_parent_to_403(
        self, isolated_policy,
    ) -> None:
        policy = isolated_policy["policy"]
        store = isolated_policy["store"]

        # 1. Disabled account -> 403 account_disabled
        store.ensure_account("acct_disabled")
        store.disable_account("acct_disabled")
        disabled_principal = Principal(
            id="tok_disabled_parent",
            name="disabled-parent",
            kind="token",
            scope=parse_scope("discovery | auth"),
            account_id="acct_disabled",
            source="file",
        )
        c_disabled = _make_test_app(policy, preset_principal=disabled_principal)
        r_dis = c_disabled.post("/v1/auth/derive", json={"scope": "discovery"})
        assert r_dis.status_code == 403
        assert r_dis.json()["error"]["code"] == "account_disabled"

        # 2. Revoked DB parent token -> 403 token_revoked
        _, db_spec = store.issue_token(
            name="will-revoke", scope="discovery | auth", account_id="acct_live",
        )
        revoked_principal = Principal(
            id=db_spec.token_id,
            name=db_spec.name,
            kind="token",
            scope=db_spec.scope,
            account_id=db_spec.account_id,
            source="db",
        )
        store.revoke(db_spec.token_id)
        c_rev = _make_test_app(policy, preset_principal=revoked_principal)
        r_rev = c_rev.post("/v1/auth/derive", json={"scope": "discovery"})
        assert r_rev.status_code == 403
        assert r_rev.json()["error"]["code"] == "token_revoked"

    def test_anonymous_dummy_bearer_attaches_anonymous_principal_except_whoami(
        self, tmp_path: Path,
    ) -> None:
        from muse.cli_impl.batches import BatchRunner, DispatchResult, build_batches_router
        from muse.core.auth_middleware import AuthAdmissionMiddleware

        store = AuthDB(tmp_path / "auth.db")
        try:
            policy = AuthPolicy(
                anonymous_scope=parse_scope("*"),
                auth_db=store,
            )

            async def _dispatch(_req):
                return DispatchResult(200, "application/json", b'{"ok": true}')

            runner = BatchRunner(dispatch_fn=_dispatch)
            app = FastAPI()
            app.add_middleware(AuthAdmissionMiddleware, policy_fn=lambda: policy)
            app.include_router(build_auth_router(policy_fn=lambda: policy))
            app.include_router(build_batches_router(runner))

            dummy = {"Authorization": "Bearer sk-openai-placeholder"}
            with TestClient(app) as client:
                # /v1/batches accepts dummy Bearer as anonymous principal (not invalid)
                r_post = client.post(
                    "/v1/batches",
                    headers=dummy,
                    json={"steps": [{"id": "v", "method": "GET", "path": "/v1/audio/speech/voices"}]},
                )
                assert r_post.status_code == 202, r_post.text
                bid = r_post.json()["batch_id"]
                assert client.get(f"/v1/batches/{bid}").status_code == 200
                assert client.get(f"/v1/batches/{bid}", headers=dummy).status_code == 200

                # /v1/auth/whoami STILL rejects invalid dummy Bearer with 403
                r_who = client.get("/v1/auth/whoami", headers=dummy)
                assert r_who.status_code == 403
                assert r_who.json()["error"]["code"] == "invalid_token"
        finally:
            store.close()

    def test_mint_write_tokens_yaml_persists_ttl_and_account_and_dry_run_notices(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("MUSE_CATALOG_DIR", str(tmp_path))
        config.reset_config()
        reset_policy_cache()

        runner = CliRunner()
        app = build_auth_app()

        # 1. Mint without --write prints a clear non-persisted notice
        r_dry = runner.invoke(
            app, ["mint", "--name", "ephemeral", "--scope", "discovery"],
        )
        assert r_dry.exit_code == 0, r_dry.output
        assert "NOT persisted" in r_dry.stdout

        # 2. Mint with --write --file persists account_id and expires_at
        tokens_yaml = tmp_path / "tokens.yaml"
        before = time.time()
        r_yaml = runner.invoke(
            app,
            [
                "mint",
                "--name",
                "tmp-yaml",
                "--scope",
                "discovery",
                "--ttl",
                "3600",
                "--account",
                "alice",
                "--write",
                "--file",
                str(tokens_yaml),
                "--json",
            ],
        )
        assert r_yaml.exit_code == 0, r_yaml.output
        minted = json.loads(r_yaml.stdout)
        assert minted["account_id"] == "alice"
        assert minted["expires_at"] is not None

        raw_yaml = yaml.safe_load(tokens_yaml.read_text(encoding="utf-8"))
        entry = raw_yaml["tokens"][0]
        assert entry["account_id"] == "alice"
        assert "expires_at" in entry

        monkeypatch.setenv("MUSE_AUTH_TOKENS_FILE", str(tokens_yaml))
        config.reset_config()
        reset_policy_cache()
        policy = load_policy()
        p_valid = policy.authenticate(f"Bearer {minted['token']}", now=before + 10)
        assert p_valid.kind == "token"
        assert p_valid.account_id == "alice"
        assert p_valid.expires_at is not None
        p_expired = policy.authenticate(f"Bearer {minted['token']}", now=before + 4000)
        assert p_expired.kind == "invalid"

    def test_auth_cli_db_flag_consistent_and_catches_auth_db_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("MUSE_CATALOG_DIR", str(tmp_path / "default_cat"))
        config.reset_config()
        reset_policy_cache()

        custom_db = tmp_path / "custom" / "auth.db"
        runner = CliRunner()
        app = build_auth_app()

        r_mint = runner.invoke(
            app,
            [
                "mint",
                "--name",
                "custom-tok",
                "--account",
                "acct_custom",
                "--scope",
                "discovery",
                "--write",
                "--db",
                str(custom_db),
                "--json",
            ],
        )
        assert r_mint.exit_code == 0, r_mint.output
        tid = json.loads(r_mint.stdout)["token_id"]

        r_list = runner.invoke(app, ["list", "--db", str(custom_db), "--json"])
        assert r_list.exit_code == 0, r_list.output
        assert [t["token_id"] for t in json.loads(r_list.stdout)["tokens"]] == [tid]

        r_accts = runner.invoke(app, ["accounts", "--db", str(custom_db), "--json"])
        assert r_accts.exit_code == 0, r_accts.output
        assert "acct_custom" in {a["id"] for a in json.loads(r_accts.stdout)["accounts"]}

        r_pol = runner.invoke(app, ["policy", "--db", str(custom_db), "--json"])
        assert r_pol.exit_code == 0, r_pol.output
        pol = json.loads(r_pol.stdout)
        assert pol["auth_db"] == str(custom_db)
        assert tid in {t["token_id"] for t in pol["tokens"]}

        r_rev = runner.invoke(app, ["revoke", tid, "--db", str(custom_db), "--json"])
        assert r_rev.exit_code == 0, r_rev.output
        assert json.loads(r_rev.stdout)["revoked"] is True

        r_dis = runner.invoke(
            app, ["disable-account", "acct_custom", "--db", str(custom_db), "--json"],
        )
        assert r_dis.exit_code == 0, r_dis.output
        assert json.loads(r_dis.stdout)["disabled"] is True

        # AuthDBError on symlinked --db is caught cleanly (exit 2, no traceback).
        bad_link = tmp_path / "bad_link.db"
        bad_link.symlink_to(tmp_path / "nowhere")
        for args in (
            ["list", "--db", str(bad_link)],
            ["revoke", "tok_x", "--db", str(bad_link)],
            ["accounts", "--db", str(bad_link)],
            ["disable-account", "acct_x", "--db", str(bad_link)],
            ["policy", "--db", str(bad_link)],
        ):
            res = runner.invoke(app, args)
            assert res.exit_code == 2, (args, res.output)
            assert res.exception is None or isinstance(res.exception, SystemExit)

    def test_disabled_and_expired_static_tokens_excluded_from_listings_policy_and_startup_warning(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
    ) -> None:
        from muse.cli import _warn_if_no_auth_configured

        monkeypatch.setenv("MUSE_CATALOG_DIR", str(tmp_path))
        monkeypatch.delenv("MUSE_TOKEN", raising=False)
        monkeypatch.delenv("MUSE_ANONYMOUS_SCOPE", raising=False)

        tokens_yaml = tmp_path / "tokens.yaml"
        tokens_yaml.write_text(
            yaml.safe_dump(
                {
                    "tokens": [
                        {
                            "id": "tok_ops",
                            "name": "ops-static",
                            "account_id": "acct_ops",
                            "sha256": hash_token("secret-ops"),
                            "scope": "discovery",
                        },
                        {
                            "id": "tok_expired",
                            "name": "expired-static",
                            "account_id": "acct_exp",
                            "sha256": hash_token("secret-exp"),
                            "scope": "discovery",
                            "expires_at": "2000-01-01T00:00:00Z",
                        },
                    ],
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        monkeypatch.setenv("MUSE_AUTH_TOKENS_FILE", str(tokens_yaml))
        config.reset_config()
        reset_policy_cache()

        db = AuthDB(tmp_path / "auth.db")
        try:
            db.ensure_account("acct_ops")
            db.disable_account("acct_ops")
        finally:
            db.close()

        # 1. muse auth list & muse auth policy exclude disabled-account and expired static tokens.
        runner = CliRunner()
        cli_app = build_auth_app()
        r_list = runner.invoke(cli_app, ["list", "--json"])
        assert r_list.exit_code == 0, r_list.output
        assert json.loads(r_list.stdout)["tokens"] == []

        r_pol = runner.invoke(cli_app, ["policy", "--json"])
        assert r_pol.exit_code == 0, r_pol.output
        assert json.loads(r_pol.stdout)["tokens"] == []

        # 2. muse serve startup warning triggers when the only static token's account is disabled.
        with caplog.at_level("WARNING", logger="muse.cli"):
            _warn_if_no_auth_configured()
        assert any("all protected endpoints will return 503" in rec.message for rec in caplog.records)

        # 3. GET /v1/auth/tokens excludes disabled-account and expired static tokens for universal callers.
        monkeypatch.setenv("MUSE_TOKEN", "root-secret")
        config.reset_config()
        reset_policy_cache()
        policy = load_policy()
        client = _make_test_app(policy)
        resp = client.get(
            "/v1/auth/tokens",
            headers={"Authorization": "Bearer root-secret"},
        )
        assert resp.status_code == 200, resp.text
        ids = [row["token_id"] for row in resp.json()["data"]]
        assert "tok_ops" not in ids
        assert "tok_expired" not in ids
        assert len(ids) == 1  # only the active root token
