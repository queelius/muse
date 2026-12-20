"""Comprehensive unit tests for Muse's universal token set-algebra engine and auth policy."""
from __future__ import annotations

import os
import stat
import subprocess
import sys
import threading

import pytest
import yaml

from muse.core import auth, config
from muse.core.auth import (
    DERIVED_PREFIX,
    EMPTY,
    TOKEN_PREFIX,
    UNIVERSAL,
    Endpoint,
    Principal,
    ScopeSyntaxError,
    classify_endpoint,
    endpoint_universe,
    generate_token,
    get_auth_db,
    hash_token,
    load_policy,
    parse_scope,
    reset_policy_cache,
    verify_secret,
    write_token_entry,
)
from muse.core.auth_db import AuthDB
from muse.core.discovery import modality_discovery


@pytest.fixture(autouse=True)
def _clean_auth_and_config(monkeypatch, tmp_path):
    """Isolate config, env vars, policy cache, and auth.db per test."""
    for env_key in (
        "MUSE_TOKEN",
        "MUSE_ANONYMOUS_SCOPE",
        "MUSE_AUTH_DB",
        "MUSE_AUTH_TOKENS_FILE",
        "MUSE_CATALOG_DIR",
        "MUSE_CONFIG",
    ):
        monkeypatch.delenv(env_key, raising=False)
    monkeypatch.setenv("MUSE_CATALOG_DIR", str(tmp_path))
    config.reset_config()
    reset_policy_cache()
    yield
    config.reset_config()
    reset_policy_cache()


# --- 1. Lazy-import hygiene ------------------------------------------------


def test_auth_module_has_no_heavy_imports():
    """Importing muse.core.auth must never pull in fastapi, httpx, torch, or ML libs."""
    code = (
        "import sys; "
        "import muse.core.auth as a; "
        "a.endpoint_universe(); "
        "a.parse_scope('inference - DELETE'); "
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
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"


# --- 2. Finite endpoint universe U & classify_endpoint ---------------------


class TestEndpointUniverse:
    def test_universe_is_deterministic_finite_and_unique(self):
        u1 = endpoint_universe()
        u2 = endpoint_universe()
        assert isinstance(u1, tuple)
        assert u1 == u2
        assert len(u1) == len(set(u1))
        assert len({(ep.method, ep.path) for ep in u1}) == len(u1)

    def test_universe_contains_all_required_static_groups(self):
        u = endpoint_universe()
        by_group = {g: {ep for ep in u if ep.group == g} for g in auth.VALID_GROUPS}

        # Discovery
        disc = {(ep.method, ep.path) for ep in by_group["discovery"]}
        for expected in (
            ("GET", "/"),
            ("GET", "/.well-known/muse.json"),
            ("GET", "/health"),
            ("GET", "/llms.txt"),
            ("GET", "/v1/capabilities"),
            ("GET", "/openapi.json"),
            ("GET", "/docs"),
            ("GET", "/redoc"),
            ("GET", "/v1/models"),
            ("GET", "/dashboard"),
            ("GET", "/dashboard/{asset}"),
            ("GET", "/dashboard/themes/{theme}"),
            ("GET", "/favicon.ico"),
        ):
            assert expected in disc

        # Telemetry
        telem = {(ep.method, ep.path) for ep in by_group["telemetry"]}
        for expected in (
            ("GET", "/status"),
            ("GET", "/snapshot.sqlite"),
            ("GET", "/v1/telemetry/report"),
            ("GET", "/v1/telemetry/series"),
            ("GET", "/v1/telemetry/profiles"),
            ("GET", "/v1/telemetry/traces"),
            ("POST", "/v1/telemetry/logs-ticket"),
            ("GET", "/v1/telemetry/logs/{model}"),
        ):
            assert expected in telem

        # Batches
        sub = {(ep.method, ep.path) for ep in by_group["batches"]}
        for expected in (
            ("POST", "/v1/batches"),
            ("GET", "/v1/batches"),
            ("GET", "/v1/batches/{batch_id}"),
            ("GET", "/v1/batches/{batch_id}/steps/{step_id}/output"),
            ("DELETE", "/v1/batches/{batch_id}"),
        ):
            assert expected in sub

        # Auth
        auth_eps = {(ep.method, ep.path) for ep in by_group["auth"]}
        for expected in (
            ("GET", "/v1/auth/whoami"),
            ("POST", "/v1/auth/derive"),
            ("GET", "/v1/auth/tokens"),
            ("DELETE", "/v1/auth/tokens/{token_id}"),
        ):
            assert expected in auth_eps

        # Admin: exactly the rows of the admin operation table
        from muse.admin.spec import ADMIN_OPS

        adm = {(ep.method, ep.path) for ep in by_group["admin"]}
        assert adm == {(op.method, op.path) for op in ADMIN_OPS}
        for expected in (
            ("POST", "/v1/admin/models/{model_id}/enable"),
            ("POST", "/v1/admin/models/probe"),
            ("POST", "/v1/admin/models/pull"),
            ("POST", "/v1/admin/models/release-idle"),
            ("DELETE", "/v1/admin/models/{model_id}"),
            ("POST", "/v1/admin/workers/{port}/restart"),
            ("GET", "/v1/admin/jobs/{job_id}"),
        ):
            assert expected in adm

    def test_universe_dynamically_includes_all_discovered_modalities(self):
        u = endpoint_universe()
        inf_map = {(ep.method, ep.path): ep.modality for ep in u if ep.group == "inference"}
        discovered = modality_discovery()
        assert len(discovered) > 20
        for tag, spec in discovered.items():
            for route in spec["routes"]:
                key = (route["method"], route["path"])
                assert key in inf_map, f"Missing route {key} for modality {tag}"
                assert inf_map[key] == tag

    def test_groups_partition_universe_cleanly(self):
        u = frozenset(endpoint_universe())
        groups = [parse_scope(g).evaluate(u) for g in auth.VALID_GROUPS]
        # Pairwise disjoint
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                assert groups[i].isdisjoint(groups[j])
        # Union equals U
        assert set().union(*groups) == u

    def test_classify_endpoint_static_template_and_live_paths(self):
        assert classify_endpoint("get", "/health") == Endpoint("GET", "/health", "discovery")
        assert classify_endpoint("GET", "/docs") == Endpoint("GET", "/docs", "discovery")
        assert classify_endpoint("GET", "/redoc") == Endpoint("GET", "/redoc", "discovery")
        assert classify_endpoint("GET", "/dashboard/base.css") == Endpoint(
            "GET", "/dashboard/{asset}", "discovery"
        )
        assert classify_endpoint("GET", "/dashboard/themes/dark.css") == Endpoint(
            "GET", "/dashboard/themes/{theme}", "discovery"
        )
        assert classify_endpoint("POST", "/v1/audio/speech/") == Endpoint(
            "POST", "/v1/audio/speech", "inference", "audio/speech"
        )
        assert classify_endpoint("GET", "/v1/audio/speech/voices/narrator") == Endpoint(
            "GET", "/v1/audio/speech/voices/{name}", "inference", "audio/speech"
        )
        assert classify_endpoint(
            "GET", "/v1/audio/speech/voices/narrator/audio"
        ) == Endpoint(
            "GET", "/v1/audio/speech/voices/{name}/audio", "inference", "audio/speech"
        )
        assert classify_endpoint("DELETE", "/v1/audio/speech/voices/narrator") == Endpoint(
            "DELETE", "/v1/audio/speech/voices/{name}", "inference", "audio/speech"
        )
        assert classify_endpoint(
            "GET", "/v1/batches/batch-42/steps/step-1/output?raw=1"
        ) == Endpoint(
            "GET", "/v1/batches/{batch_id}/steps/{step_id}/output", "batches"
        )
        assert classify_endpoint("GET", "/v1/telemetry/logs/kokoro-82m") == Endpoint(
            "GET", "/v1/telemetry/logs/{model}", "telemetry"
        )
        assert classify_endpoint("POST", "/v1/admin/models/kokoro-82m/enable") == Endpoint(
            "POST", "/v1/admin/models/{model_id}/enable", "admin"
        )
        assert classify_endpoint("DELETE", "/v1/auth/tokens/tok_deadbeef1234") == Endpoint(
            "DELETE", "/v1/auth/tokens/{token_id}", "auth"
        )
        # Unlisted prefix fallbacks
        assert classify_endpoint("GET", "/v1/admin/memory").group == "admin"
        assert classify_endpoint("GET", "/v1/telemetry/summary").group == "telemetry"
        # Explicit modality override
        custom = classify_endpoint("POST", "/v1/custom", modality="custom/thing")
        assert custom == Endpoint("POST", "/v1/custom", "inference", "custom/thing")


# --- 3. Boolean set algebra & ScopeExpr parser -----------------------------


class TestScopeAlgebra:
    def test_universal_and_empty_constants(self):
        u = frozenset(endpoint_universe())
        assert UNIVERSAL.evaluate(u) == u
        assert UNIVERSAL.is_universal(u)
        assert not UNIVERSAL.is_empty(u)
        assert parse_scope("all").evaluate(u) == u

        assert EMPTY.evaluate(u) == frozenset()
        assert EMPTY.is_empty(u)
        assert not EMPTY.is_universal(u)
        assert parse_scope("empty").evaluate(u) == frozenset()

    def test_boolean_algebra_laws(self):
        u = frozenset(endpoint_universe())
        a = parse_scope("inference")
        b = parse_scope("GET")
        c = parse_scope("modality:audio/*")

        # Identity & domination
        assert (a | EMPTY).evaluate(u) == a.evaluate(u)
        assert (a & UNIVERSAL).evaluate(u) == a.evaluate(u)
        assert (a | UNIVERSAL).evaluate(u) == u
        assert (a & EMPTY).evaluate(u) == frozenset()

        # Idempotence
        assert (a | a).evaluate(u) == a.evaluate(u)
        assert (a & a).evaluate(u) == a.evaluate(u)

        # Complement & double negation
        assert (a | ~a).evaluate(u) == u
        assert (a & ~a).evaluate(u) == frozenset()
        assert (~~a).evaluate(u) == a.evaluate(u)
        assert parse_scope("!inference").evaluate(u) == (~a).evaluate(u)
        assert parse_scope("!!inference").evaluate(u) == a.evaluate(u)

        # De Morgan's laws
        assert (~(a | b)).evaluate(u) == ((~a) & (~b)).evaluate(u)
        assert (~(a & b)).evaluate(u) == ((~a) | (~b)).evaluate(u)

        # Difference identity: a - b == a & ~b
        assert (a - b).evaluate(u) == (a & (~b)).evaluate(u)

        # Distributivity
        assert (a & (b | c)).evaluate(u) == ((a & b) | (a & c)).evaluate(u)
        assert (a | (b & c)).evaluate(u) == ((a | b) & (a | c)).evaluate(u)

        # Subset reflexivity & transitivity
        assert c.is_subset_of(a, u)
        assert a.is_subset_of(UNIVERSAL, u)
        assert EMPTY.is_subset_of(c, u)
        assert not a.is_subset_of(c, u)

    def test_operator_precedence_and_associativity(self):
        u = frozenset(endpoint_universe())

        # Precedence: ~ > & > - > |
        # `a | b - c` == `a | (b - c)`
        e1 = parse_scope("discovery | batches - DELETE")
        e2 = parse_scope("discovery | (batches - DELETE)")
        assert e1.evaluate(u) == e2.evaluate(u)
        # Note: DELETE /v1/batches/{batch_id} is excluded, GET /health is included
        assert e1.matches(classify_endpoint("GET", "/health"))
        assert not e1.matches(classify_endpoint("DELETE", "/v1/batches/b1"))
        assert e1.matches(classify_endpoint("POST", "/v1/batches"))

        # `a & b - c` == `(a & b) - c` vs `a - b & c` == `a - (b & c)`
        e3 = parse_scope("inference - modality:audio/* & DELETE")
        e4 = parse_scope("inference - (modality:audio/* & DELETE)")
        assert e3.evaluate(u) == e4.evaluate(u)
        assert e3.matches(classify_endpoint("POST", "/v1/audio/speech"))
        assert not e3.matches(classify_endpoint("DELETE", "/v1/audio/speech/voices/bob"))

        # Left-associativity of `-`: `a - b - c` == `(a - b) - c` != `a - (b - c)`
        left = parse_scope("* - admin - telemetry")
        grouped_left = parse_scope("(* - admin) - telemetry")
        grouped_right = parse_scope("* - (admin - telemetry)")
        assert left.evaluate(u) == grouped_left.evaluate(u)
        assert left.evaluate(u) != grouped_right.evaluate(u)
        assert not left.matches(classify_endpoint("GET", "/v1/telemetry/traces"))
        assert grouped_right.matches(classify_endpoint("GET", "/v1/telemetry/traces"))

        # Unary complement binds tighter than &
        e5 = parse_scope("~DELETE & batches")
        e6 = parse_scope("(~DELETE) & batches")
        assert e5.evaluate(u) == e6.evaluate(u)
        assert not e5.matches(classify_endpoint("DELETE", "/v1/batches/b1"))
        assert e5.matches(classify_endpoint("POST", "/v1/batches"))

    def test_canonical_raw_roundtrips_through_parse_scope(self):
        u = frozenset(endpoint_universe())
        expressions = [
            "discovery | (batches - DELETE)",
            "(discovery | batches) - DELETE",
            "* - (admin - telemetry)",
            "~(admin | telemetry) & ~DELETE",
            "inference - (modality:image/* | modality:video/*)",
            "POST /v1/audio/speech | GET /v1/audio/speech/voices/{name}",
            "~POST /v1/3d/from-image",
        ]
        for raw in expressions:
            expr = parse_scope(raw)
            reparsed = parse_scope(expr.raw)
            assert reparsed.evaluate(u) == expr.evaluate(u), (
                f"Roundtrip mismatch for {raw!r} -> {expr.raw!r}"
            )

    def test_method_and_modality_atoms(self):
        u = frozenset(endpoint_universe())
        get_only = parse_scope("GET & *")
        assert all(ep.method == "GET" for ep in get_only.evaluate(u))
        assert len(get_only.evaluate(u)) > 0

        audio = parse_scope("modality:audio/*")
        audio_eps = audio.evaluate(u)
        assert len(audio_eps) > 0
        assert all(ep.modality and ep.modality.startswith("audio/") for ep in audio_eps)
        assert audio.matches(classify_endpoint("POST", "/v1/audio/speech"))
        assert not audio.matches(classify_endpoint("POST", "/v1/images/generations"))
        assert not audio.matches(classify_endpoint("GET", "/health"))

        speech_only = parse_scope("modality:audio/speech")
        assert speech_only.matches(classify_endpoint("POST", "/v1/audio/speech"))
        assert speech_only.matches(classify_endpoint("GET", "/v1/audio/speech/voices/alice"))
        assert not speech_only.matches(classify_endpoint("POST", "/v1/audio/transcriptions"))

    def test_exact_route_templates_and_rejection_of_wildcards_and_unknowns(self):
        # Method-prefixed exact route
        tts = parse_scope("POST /v1/audio/speech")
        assert tts.matches(classify_endpoint("POST", "/v1/audio/speech"))
        assert not tts.matches(classify_endpoint("GET", "/v1/audio/speech"))
        assert not tts.matches(classify_endpoint("POST", "/v1/audio/transcriptions"))

        # Exact template route matches concrete live paths mapped by classify_endpoint
        tpl = parse_scope("GET /v1/audio/speech/voices/{name}")
        assert tpl.matches(classify_endpoint("GET", "/v1/audio/speech/voices/narrator"))
        assert tpl.matches(classify_endpoint("GET", "/v1/audio/speech/voices/alice"))
        assert not tpl.matches(classify_endpoint("GET", "/v1/audio/speech/voices/narrator/audio"))
        assert not tpl.matches(classify_endpoint("DELETE", "/v1/audio/speech/voices/narrator"))

        # Bare exact route matches all methods defined for that route template
        voices_all = parse_scope("/v1/audio/speech/voices/{name}")
        assert voices_all.matches(classify_endpoint("GET", "/v1/audio/speech/voices/narrator"))
        assert voices_all.matches(classify_endpoint("DELETE", "/v1/audio/speech/voices/narrator"))

        # Wildcard route patterns and concrete sub-paths inside {param} are rejected
        for bad in (
            "GET /v1/audio/speech/voices*",
            "/v1/audio/*",
            "GET /v1/audio/speech/voices/???",
            "GET /v1/audio/speech/voices/[a-z]*",
            "GET /v1/audio/speech/voices/narrator",
            "POST /v1/does/not/exist",
            "DELETE /v1/audio/speech",
        ):
            with pytest.raises(ScopeSyntaxError):
                parse_scope(bad)

        # Hyphenated exact paths parse without breaking on '-'
        hyphen = parse_scope("POST /v1/3d/from-image | POST /v1/telemetry/logs-ticket | GET /llms.txt")
        assert hyphen.matches(classify_endpoint("POST", "/v1/3d/from-image"))
        assert hyphen.matches(classify_endpoint("POST", "/v1/telemetry/logs-ticket"))
        assert hyphen.matches(classify_endpoint("GET", "/llms.txt"))

    def test_list_shorthand(self):
        u = frozenset(endpoint_universe())
        assert parse_scope([]).is_empty(u)
        assert parse_scope(["*", "-admin"]).evaluate(u) == parse_scope("* - admin").evaluate(u)
        assert parse_scope(["inference", "!DELETE"]).evaluate(u) == parse_scope(
            "inference - DELETE"
        ).evaluate(u)
        assert parse_scope(
            ["discovery", "batches", "-DELETE", "!POST /v1/batches"]
        ).evaluate(u) == parse_scope(
            "(discovery | batches) - DELETE - POST /v1/batches"
        ).evaluate(u)
        # Only negative entries -> subtract from empty union -> EMPTY
        assert parse_scope(["-admin"]).is_empty(u)

    def test_named_sets_and_cycle_detection(self):
        sets = {
            "voice": "modality:audio/speech | modality:audio/transcription | modality:audio/alignment",
            "voice-readonly": ["voice", "-DELETE", "-PATCH"],
            "agent": "voice-readonly | discovery",
        }
        expr = parse_scope("agent | batches - DELETE", named_sets=sets)
        assert expr.matches(classify_endpoint("POST", "/v1/audio/speech"))
        assert expr.matches(classify_endpoint("GET", "/health"))
        assert not expr.matches(classify_endpoint("DELETE", "/v1/audio/speech/voices/bob"))
        assert not expr.matches(classify_endpoint("DELETE", "/v1/batches/b1"))
        assert expr.matches(classify_endpoint("POST", "/v1/batches"))

        # Direct cycle
        with pytest.raises(ScopeSyntaxError, match="cyclic"):
            parse_scope("a", named_sets={"a": "a | discovery"})

        # Indirect cycle
        with pytest.raises(ScopeSyntaxError, match="cyclic"):
            parse_scope("a", named_sets={"a": "b", "b": "c", "c": "a & GET"})

        # Unknown atom
        with pytest.raises(ScopeSyntaxError, match="unknown"):
            parse_scope("nonexistent_set")

    @pytest.mark.parametrize(
        "bad",
        [
            "",
            "   ",
            "()",
            "(inference",
            "inference)",
            "inference |",
            "| inference",
            "inference &",
            "& inference",
            "-admin",
            "inference -",
            "inference | | batches",
            "inference batches",
            "modality:",
            "modality: | admin",
            "*foo",
            "inference @ admin",
            [""],
            ["-"],
            ["!"],
            ["inference", ""],
        ],
    )
    def test_syntax_errors(self, bad):
        with pytest.raises(ScopeSyntaxError):
            parse_scope(bad)


# --- 4. Token hashing, generation & constant-time verification -------------


class TestTokenCrypto:
    def test_generate_token_prefixes_and_entropy(self):
        t1 = generate_token()
        t2 = generate_token()
        d1 = generate_token(derived=True)
        assert t1.startswith(TOKEN_PREFIX)
        assert not t1.startswith(DERIVED_PREFIX)
        assert d1.startswith(DERIVED_PREFIX)
        assert t1 != t2
        assert len(t1) >= 40
        assert len(d1) >= 40

    def test_hash_and_verify_secret_including_non_ascii(self):
        raw = generate_token()
        digest = hash_token(raw)
        assert digest.startswith("sha256:")
        assert len(digest) == len("sha256:") + 64

        assert verify_secret(raw, secret=raw)
        assert verify_secret(raw, secret_sha256=digest)
        assert verify_secret(raw, secret_sha256=digest.upper())
        assert verify_secret(raw, secret_sha256=digest.removeprefix("sha256:"))

        assert not verify_secret(raw + "x", secret=raw)
        assert not verify_secret(raw + "x", secret_sha256=digest)
        assert not verify_secret("", secret="")
        assert not verify_secret("", secret_sha256=digest)
        assert not verify_secret(raw)
        assert not verify_secret(raw, secret_sha256="sha256:nothex")

        # Non-ASCII credentials (latin-1 / emoji) must never raise TypeError
        non_ascii = "muse_café_🚀_token"
        assert verify_secret(non_ascii, secret=non_ascii)
        assert verify_secret(non_ascii, secret_sha256=hash_token(non_ascii))
        assert not verify_secret(non_ascii, secret=raw)
        assert not verify_secret(non_ascii, secret_sha256=digest)


# --- 5. AuthDB derived-token attenuation, expiry & recursive revocation ----


class TestDerivedTokensInAuthDB:
    def test_attenuation_cannot_escalate_and_rejects_empty(self, tmp_path):
        store = AuthDB(tmp_path / "auth.db")
        parent = Principal(
            id="tok_parent",
            name="voice-parent",
            kind="token",
            scope=parse_scope("modality:audio/speech"),
            account_id="acct_voice",
        )

        # Requesting '*' or 'admin | modality:audio/speech' attenuates to parent.scope!
        raw_child, spec = store.derive(
            parent,
            parse_scope("admin | modality:audio/speech"),
            name="child-1",
            ttl_seconds=600.0,
            now=1000.0,
        )
        assert raw_child.startswith(DERIVED_PREFIX)
        assert spec.parent_id == "tok_parent"
        assert spec.account_id == "acct_voice"
        assert spec.source == "derived"
        assert spec.secret_sha256 == hash_token(raw_child)
        assert spec.scope.is_subset_of(parent.scope)
        assert not spec.scope.matches(classify_endpoint("GET", "/v1/admin/jobs"))
        assert spec.scope.matches(classify_endpoint("POST", "/v1/audio/speech"))
        assert spec.expires_at == 1600.0

        # Requesting disjoint scope ('admin') produces empty intersection -> ValueError
        with pytest.raises(ValueError, match="derived scope is empty"):
            store.derive(parent, parse_scope("admin"), now=1000.0)

        # Raw secret is never stored on TokenSpec
        assert raw_child not in repr(spec)
        store.close()

    def test_ttl_capping_and_expiry_pruning(self, tmp_path):
        store = AuthDB(tmp_path / "auth.db")
        parent = Principal(
            id="tok_p",
            name="p",
            kind="token",
            scope=UNIVERSAL,
            expires_at=2000.0,
        )

        # Capped by max_ttl_seconds
        raw1, spec1 = store.derive(
            parent,
            parse_scope("inference"),
            ttl_seconds=999999.0,
            max_ttl_seconds=500.0,
            now=1000.0,
        )
        assert spec1.expires_at == 1500.0
        assert store.match(raw1, now=1499.0) == spec1
        assert store.match(raw1, now=1500.0) is None

        # Capped by parent.expires_at when earlier than now + ttl
        raw2, spec2 = store.derive(
            parent,
            parse_scope("discovery"),
            ttl_seconds=3600.0,
            max_ttl_seconds=86400.0,
            now=1800.0,
        )
        assert spec2.expires_at == 2000.0
        assert store.match(raw2, now=1999.0) == spec2
        assert store.match(raw2, now=2000.0) is None
        assert store.list_active(include_all=True, now=2000.0) == []

        # Expired parent cannot derive
        with pytest.raises(ValueError, match="expired"):
            store.derive(parent, parse_scope("discovery"), now=2000.0)

        # Non-positive TTL rejected
        with pytest.raises(ValueError, match="positive"):
            store.derive(parent, parse_scope("discovery"), ttl_seconds=0, now=1000.0)
        store.close()

    def test_recursive_revocation_and_owner_listing(self, tmp_path):
        store = AuthDB(tmp_path / "auth.db")
        root = Principal(
            id="tok_root", name="root", kind="token", scope=UNIVERSAL, account_id="root",
        )

        raw_a, spec_a = store.derive(root, parse_scope("inference | batches"), name="a", now=100.0)
        p_a = Principal(
            id=spec_a.token_id, name=spec_a.name, kind="derived", scope=spec_a.scope,
            account_id=spec_a.account_id, source="derived", parent_id=spec_a.parent_id,
        )

        raw_b, spec_b = store.derive(p_a, parse_scope("inference"), name="b", now=100.0)
        p_b = Principal(
            id=spec_b.token_id, name=spec_b.name, kind="derived", scope=spec_b.scope,
            account_id=spec_b.account_id, source="derived", parent_id=spec_b.parent_id,
        )

        raw_c, spec_c = store.derive(p_b, parse_scope("modality:audio/*"), name="c", now=100.0)

        # Sibling branch directly under root
        raw_s, spec_s = store.derive(root, parse_scope("discovery"), name="sibling", now=100.0)

        # Owner listing sees full subtree
        owned_by_a = {s.token_id for s in store.list_active(owner_id=spec_a.token_id, now=100.0)}
        assert owned_by_a == {spec_a.token_id, spec_b.token_id, spec_c.token_id}

        owned_by_root = {s.token_id for s in store.list_active(owner_id="tok_root", now=100.0)}
        assert owned_by_root == {spec_a.token_id, spec_b.token_id, spec_c.token_id, spec_s.token_id}

        # Revoking `a` recursively revokes a, b, c while leaving sibling untouched!
        revoked = store.revoke(spec_a.token_id)
        assert set(revoked) == {spec_a.token_id, spec_b.token_id, spec_c.token_id}
        assert store.match(raw_a, now=100.0) is None
        assert store.match(raw_b, now=100.0) is None
        assert store.match(raw_c, now=100.0) is None
        assert store.match(raw_s, now=100.0) == spec_s

        # Revoking unknown id returns []
        assert store.revoke("tok_nonexistent") == []
        store.close()

    def test_thread_safety(self, tmp_path):
        store = AuthDB(tmp_path / "auth.db")
        root = Principal(
            id="tok_root", name="root", kind="token", scope=UNIVERSAL, account_id="root",
        )
        errors: list[Exception] = []

        def worker(idx: int) -> None:
            try:
                raw, spec = store.derive(root, parse_scope("inference"), name=f"w{idx}")
                assert store.match(raw) == spec
                store.list_active(owner_id="tok_root")
                assert spec.token_id in store.revoke(spec.token_id)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(16)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors
        assert store.list_active(include_all=True) == []
        store.close()


# --- 6. AuthPolicy authenticate & authorize --------------------------------


class TestAuthPolicy:
    def test_closed_by_default_503_codes(self):
        policy = load_policy()
        # Closed-by-default: anonymous is `none` and no tokens configured.
        d_health = policy.authorize(classify_endpoint("GET", "/health"), None)
        assert not d_health.allowed and d_health.status == 503 and d_health.code == "endpoint_disabled"

        d_inf = policy.authorize(classify_endpoint("POST", "/v1/audio/speech"), None)
        assert not d_inf.allowed and d_inf.status == 503 and d_inf.code == "endpoint_disabled"

        d_sub = policy.authorize(classify_endpoint("POST", "/v1/batches"), None)
        assert not d_sub.allowed and d_sub.status == 503 and d_sub.code == "endpoint_disabled"

        d_adm = policy.authorize(classify_endpoint("GET", "/v1/admin/jobs"), None)
        assert not d_adm.allowed and d_adm.status == 503 and d_adm.code == "admin_disabled"

        d_tel = policy.authorize(classify_endpoint("GET", "/v1/telemetry/traces"), None)
        assert not d_tel.allowed and d_tel.status == 503 and d_tel.code == "dashboard_closed"

        d_auth = policy.authorize(classify_endpoint("GET", "/v1/auth/whoami"), None)
        assert not d_auth.allowed and d_auth.status == 503 and d_auth.code == "endpoint_disabled"

    def test_missing_invalid_and_insufficient_scope_decisions(self, monkeypatch, tmp_path):
        root_secret = generate_token()
        inf_secret = generate_token()
        monkeypatch.setenv("MUSE_TOKEN", root_secret)
        monkeypatch.setenv("MUSE_ANONYMOUS_SCOPE", "discovery")
        (tmp_path / "tokens.yaml").write_text(
            yaml.safe_dump({
                "tokens": [
                    {
                        "name": "inference",
                        "sha256": hash_token(inf_secret),
                        "scope": "inference | batches",
                    },
                ],
            }),
            encoding="utf-8",
        )

        policy = load_policy()
        ep_admin = classify_endpoint("POST", "/v1/admin/models/kokoro-82m/enable")
        ep_speech = classify_endpoint("POST", "/v1/audio/speech")
        ep_health = classify_endpoint("GET", "/health")

        # Anonymous allowed on discovery when opted in, gets 401 missing_token on inference & admin
        assert policy.authorize(ep_health, None).allowed
        d1 = policy.authorize(ep_speech, None)
        assert not d1.allowed and d1.status == 401 and d1.code == "missing_token"

        d2 = policy.authorize(ep_admin, None)
        assert not d2.allowed and d2.status == 401 and d2.code == "missing_token"

        # Non-Bearer Authorization header treated as missing_token
        d_basic = policy.authorize(ep_admin, "Basic dXNlcjpwYXNz")
        assert not d_basic.allowed and d_basic.status == 401 and d_basic.code == "missing_token"

        # Invalid bearer -> 403 invalid_token
        d_bad = policy.authorize(ep_health, "Bearer wrong_secret")
        assert not d_bad.allowed and d_bad.status == 403 and d_bad.code == "invalid_token"
        assert d_bad.principal.kind == "invalid"

        # Case-insensitive Bearer scheme works
        d_inf_ok = policy.authorize(ep_speech, f"bearer {inf_secret}")
        assert d_inf_ok.allowed and d_inf_ok.principal.name == "inference"

        # Valid inference token denied on admin -> 403 insufficient_scope (never echoes secret!)
        d_insuff = policy.authorize(ep_admin, f"Bearer {inf_secret}")
        assert not d_insuff.allowed and d_insuff.status == 403 and d_insuff.code == "insufficient_scope"
        assert inf_secret not in (d_insuff.message or "")
        assert root_secret not in (d_insuff.message or "")

        # Root MUSE_TOKEN allowed everywhere
        assert policy.authorize(ep_admin, f"BEARER {root_secret}").allowed
        assert policy.authorize(ep_speech, f"Bearer {root_secret}").allowed

    def test_derived_token_authorizes_via_policy(self, monkeypatch):
        root_secret = generate_token()
        monkeypatch.setenv("MUSE_TOKEN", root_secret)
        store = get_auth_db(create=True)
        policy = load_policy(auth_db=store)

        parent = policy.authenticate(f"Bearer {root_secret}")
        raw_child, spec = store.derive(
            parent,
            parse_scope("modality:audio/speech - DELETE"),
            name="tts-worker",
            ttl_seconds=60.0,
            now=500.0,
        )

        ep_speak = classify_endpoint("POST", "/v1/audio/speech")
        ep_del_voice = classify_endpoint("DELETE", "/v1/audio/speech/voices/bob")
        ep_img = classify_endpoint("POST", "/v1/images/generations")

        d_ok = policy.authorize(ep_speak, f"Bearer {raw_child}", now=510.0)
        assert d_ok.allowed and d_ok.principal.kind == "derived" and d_ok.principal.id == spec.token_id

        d_del = policy.authorize(ep_del_voice, f"Bearer {raw_child}", now=510.0)
        assert not d_del.allowed and d_del.status == 403 and d_del.code == "insufficient_scope"

        d_img = policy.authorize(ep_img, f"Bearer {raw_child}", now=510.0)
        assert not d_img.allowed and d_img.status == 403 and d_img.code == "insufficient_scope"

        # After expiry -> invalid_token
        d_exp = policy.authorize(ep_speak, f"Bearer {raw_child}", now=560.0)
        assert not d_exp.allowed and d_exp.status == 403 and d_exp.code == "invalid_token"

    def test_derived_tokens_end_with_their_static_parent(self, monkeypatch):
        old_root, new_root = generate_token(), generate_token()
        monkeypatch.setenv("MUSE_TOKEN", old_root)
        store = get_auth_db(create=True)
        policy = load_policy(auth_db=store)
        ep = classify_endpoint("POST", "/v1/audio/speech")

        parent = policy.authenticate(f"Bearer {old_root}")
        raw_child, _ = store.derive(parent, parse_scope("inference"), name="child")
        child = policy.authenticate(f"Bearer {raw_child}")
        assert child.kind == "derived"
        raw_grandchild, _ = store.derive(child, parse_scope("inference"), name="grandchild")
        assert policy.authorize(ep, f"Bearer {raw_grandchild}").allowed

        # Replacing the static root ends every token derived from it.
        monkeypatch.setenv("MUSE_TOKEN", new_root)
        reset_policy_cache()
        rotated = load_policy(auth_db=get_auth_db(create=True))
        assert rotated.authorize(ep, f"Bearer {new_root}").allowed
        for raw in (old_root, raw_child, raw_grandchild):
            denied = rotated.authorize(ep, f"Bearer {raw}")
            assert not denied.allowed and denied.code == "invalid_token"

        # Restoring it restores them: nothing was revoked in auth.db.
        monkeypatch.setenv("MUSE_TOKEN", old_root)
        reset_policy_cache()
        restored = load_policy(auth_db=get_auth_db(create=True))
        assert restored.authorize(ep, f"Bearer {raw_grandchild}").allowed


# --- 7. load_policy, tokens.yaml caching & write_token_entry ---------------


class TestPolicyPersistence:
    def test_load_policy_reads_muse_token_and_anonymous_scope(self, monkeypatch):
        tok = generate_token()
        monkeypatch.setenv("MUSE_TOKEN", tok)
        monkeypatch.setenv("MUSE_ANONYMOUS_SCOPE", "telemetry")

        policy = load_policy()
        # Telemetry open to anonymous when auth.anonymous_scope grants it
        assert policy.authorize(classify_endpoint("GET", "/v1/telemetry/traces"), None).allowed
        # MUSE_TOKEN grants universal access
        assert policy.authorize(classify_endpoint("GET", "/v1/admin/jobs"), f"Bearer {tok}").allowed
        assert policy.authenticate(f"Bearer {tok}").is_universal()

    def test_tokens_yaml_schema_sets_overrides_and_expiry(self, tmp_path):
        voice_secret = generate_token()
        plain_secret = generate_token()
        expired_secret = generate_token()
        tokens_file = tmp_path / "tokens.yaml"
        tokens_file.write_text(
            yaml.safe_dump(
                {
                    "anonymous": "discovery",
                    "sets": {
                        "voice": "modality:audio/speech | modality:audio/transcription | modality:audio/alignment",
                    },
                    "tokens": [
                        {
                            "name": "voice-agent",
                            "sha256": hash_token(voice_secret),
                            "scope": "voice | batches - DELETE",
                            "expires_at": "2099-01-01T00:00:00Z",
                        },
                        {
                            "name": "plain-agent",
                            "secret": plain_secret,
                            "scope": ["discovery", "modality:image/*"],
                            "expires_at": None,
                        },
                        {
                            "name": "expired-agent",
                            "sha256": hash_token(expired_secret),
                            "scope": "*",
                            "expires_at": "2020-01-01T00:00:00Z",
                        },
                    ],
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )

        policy = load_policy()
        assert "voice" in policy.named_sets

        # Anonymous override honored (inference is closed -> 401 since voice-agent grants audio/speech)
        assert policy.authorize(classify_endpoint("GET", "/health"), None).allowed
        d_anon_speech = policy.authorize(classify_endpoint("POST", "/v1/audio/speech"), None)
        assert not d_anon_speech.allowed and d_anon_speech.status == 401

        # voice-agent scope: voice | (batches - DELETE)
        assert policy.authorize(classify_endpoint("POST", "/v1/audio/speech"), f"Bearer {voice_secret}").allowed
        assert policy.authorize(classify_endpoint("POST", "/v1/batches"), f"Bearer {voice_secret}").allowed
        d_sub_del = policy.authorize(classify_endpoint("DELETE", "/v1/batches/b1"), f"Bearer {voice_secret}")
        assert not d_sub_del.allowed and d_sub_del.code == "insufficient_scope"

        # plain-agent secret hashed in memory (never stored raw)
        assert policy.authorize(classify_endpoint("POST", "/v1/images/generations"), f"Bearer {plain_secret}").allowed
        for spec in policy.tokens:
            assert plain_secret not in repr(spec)

        # expired-agent rejected: 403 invalid_token on an active-token endpoint,
        # and 503 admin_disabled when no active token grants admin at all.
        d_exp_speech = policy.authorize(classify_endpoint("POST", "/v1/audio/speech"), f"Bearer {expired_secret}")
        assert not d_exp_speech.allowed and d_exp_speech.status == 403 and d_exp_speech.code == "invalid_token"
        d_exp_admin = policy.authorize(classify_endpoint("GET", "/v1/admin/jobs"), f"Bearer {expired_secret}")
        assert not d_exp_admin.allowed and d_exp_admin.status == 503 and d_exp_admin.code == "admin_disabled"

    def test_write_token_entry_atomic_mode_and_cache_invalidation(self, tmp_path):
        tokens_file = tmp_path / "tokens.yaml"
        tok1 = generate_token()
        tok2 = generate_token()

        # Seed file with sets & anonymous override
        tokens_file.write_text(
            yaml.safe_dump(
                {
                    "anonymous": "discovery",
                    "sets": {"tts": "modality:audio/speech"},
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )

        p1 = load_policy()
        assert len(p1.tokens) == 0

        # Add entry
        written = write_token_entry(
            tokens_file,
            name="speaker",
            scope="tts - DELETE",
            secret_sha256=hash_token(tok1),
        )
        assert written == tokens_file
        if os.name == "posix":
            mode = stat.S_IMODE(tokens_file.stat().st_mode)
            assert mode == 0o600

        # Cache invalidates automatically and preserves anonymous + sets
        p2 = load_policy()
        assert p2.anonymous_scope.evaluate() == parse_scope("discovery").evaluate()
        assert "tts" in p2.named_sets
        assert p2.authorize(classify_endpoint("POST", "/v1/audio/speech"), f"Bearer {tok1}").allowed
        assert not p2.authorize(
            classify_endpoint("DELETE", "/v1/audio/speech/voices/alice"),
            f"Bearer {tok1}",
        ).allowed

        # Updating same name replaces in place without duplicating
        write_token_entry(
            tokens_file,
            name="speaker",
            scope="tts",
            secret_sha256=hash_token(tok2),
        )
        p3 = load_policy()
        assert len([t for t in p3.tokens if t.name == "speaker"]) == 1
        assert not p3.authorize(classify_endpoint("POST", "/v1/audio/speech"), f"Bearer {tok1}").allowed
        assert p3.authorize(
            classify_endpoint("DELETE", "/v1/audio/speech/voices/alice"),
            f"Bearer {tok2}",
        ).allowed

        # Invalid scope rejected before touching disk
        with pytest.raises(ScopeSyntaxError):
            write_token_entry(
                tokens_file,
                name="bad",
                scope="nonexistent_atom",
                secret_sha256=hash_token(tok2),
            )
