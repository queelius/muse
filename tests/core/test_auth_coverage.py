"""Exact finite Boolean algebra invariants, universe caching, and policy tests.

Replaces the legacy NFA/Kleene partial-coverage suite now that scope atoms name
only exact subsets of Muse's finite endpoint universe ``U``.
"""
from __future__ import annotations

import pytest
import yaml

from muse.core import auth, config, discovery
from muse.core.auth import (
    EMPTY,
    UNIVERSAL,
    AuthPolicy,
    Principal,
    ScopeSyntaxError,
    TokenSpec,
    classify_endpoint,
    endpoint_universe,
    get_auth_db,
    hash_token,
    load_policy,
    parse_scope,
    reset_policy_cache,
)
from muse.core.auth_db import AuthDB

AUTH_ENV_VARS = (
    "MUSE_TOKEN",
    "MUSE_ANONYMOUS_SCOPE",
    "MUSE_AUTH_DB",
    "MUSE_AUTH_TOKENS_FILE",
)


@pytest.fixture(autouse=True)
def _clean_auth(monkeypatch, tmp_path):
    for var in AUTH_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("MUSE_CATALOG_DIR", str(tmp_path))
    config.reset_config()
    reset_policy_cache()
    yield
    config.reset_config()
    reset_policy_cache()


# --- Exact finite Boolean algebra properties --------------------------------


_SAMPLE_SCOPES = (
    "*",
    "none",
    "discovery",
    "inference",
    "batches",
    "telemetry",
    "auth",
    "admin",
    "GET",
    "POST",
    "DELETE",
    "modality:audio/*",
    "modality:audio/speech",
    "POST /v1/audio/speech",
    "GET /v1/audio/speech/voices/{name}",
    "/v1/batches/{batch_id}",
    "discovery | modality:audio/speech | batches - DELETE",
    "~admin & ~DELETE",
)


@pytest.mark.parametrize("raw", _SAMPLE_SCOPES)
def test_matches_equals_membership_in_evaluate_for_every_endpoint_in_u(raw):
    u = endpoint_universe()
    scope = parse_scope(raw)
    evaluated = scope.evaluate(u)
    assert evaluated == frozenset(ep for ep in u if scope.matches(ep))
    assert scope.is_empty(u) == (len(evaluated) == 0)
    assert scope.is_universal(u) == (len(evaluated) == len(u))
    # Double negation and complement partition U exactly.
    assert (~(~scope)).evaluate(u) == evaluated
    assert (scope | ~scope).is_universal(u)
    assert (scope & ~scope).is_empty(u)


def test_boolean_algebra_laws_and_exact_subset_over_u():
    u = endpoint_universe()
    a = parse_scope("discovery | modality:audio/speech | batches")
    b = parse_scope("modality:audio/* | telemetry")
    c = parse_scope("GET | POST /v1/audio/speech")

    # Commutativity, associativity, distributivity, De Morgan
    assert (a | b).evaluate(u) == (b | a).evaluate(u)
    assert (a & b).evaluate(u) == (b & a).evaluate(u)
    assert ((a | b) | c).evaluate(u) == (a | (b | c)).evaluate(u)
    assert ((a & b) & c).evaluate(u) == (a & (b & c)).evaluate(u)
    assert (a & (b | c)).evaluate(u) == ((a & b) | (a & c)).evaluate(u)
    assert (~(a | b)).evaluate(u) == (~a & ~b).evaluate(u)
    assert (~(a & b)).evaluate(u) == (~a | ~b).evaluate(u)
    assert (a - b).evaluate(u) == (a & ~b).evaluate(u)

    # Exact subset equivalence
    assert (a & b).is_subset_of(a, u)
    assert (a - b).is_subset_of(a, u)
    assert parse_scope("POST /v1/audio/speech").is_subset_of(parse_scope("modality:audio/speech"), u)
    assert not a.is_subset_of(b, u)
    assert parse_scope("discovery | inference | batches | telemetry | admin | auth").is_universal(u)
    assert not parse_scope("* - GET /v1/audio/speech/voices/{name}").is_universal(u)


@pytest.mark.parametrize(
    "bad_expr",
    [
        "GET /v1/audio/speech/voices*",
        "/v1/audio/*",
        "GET /v1/audio/speech/voices/???",
        "GET /v1/audio/speech/voices/[a-m]*",
        "GET /v1/audio/speech/voices/narrator",
        "POST /v1/batches/abc123",
        "POST /v1/nonexistent",
        "DELETE /v1/models",
    ],
)
def test_wildcards_and_unknown_routes_are_rejected(bad_expr):
    with pytest.raises(ScopeSyntaxError):
        parse_scope(bad_expr)


def test_docs_redoc_and_dashboard_assets_are_discovery_endpoints():
    u = frozenset(endpoint_universe())
    for method, path in (
        ("GET", "/docs"),
        ("GET", "/redoc"),
        ("GET", "/dashboard"),
        ("GET", "/dashboard/{asset}"),
        ("GET", "/dashboard/themes/{theme}"),
    ):
        ep = classify_endpoint(method, path)
        assert ep in u
        assert ep.group == "discovery"
    assert classify_endpoint("GET", "/dashboard/base.css").group == "discovery"
    assert classify_endpoint("GET", "/dashboard/themes/dark.css").group == "discovery"


# --- Universe memoization & classifier --------------------------------------


def test_modality_routes_is_one_immutable_projection_of_discovery():
    routes = discovery.modality_routes()
    assert isinstance(routes, tuple)
    assert routes is discovery.modality_routes()
    assert ("audio/speech", "POST", "/v1/audio/speech") in routes
    assert ("audio/speech", "GET", "/v1/audio/speech/voices/{name}") in routes
    assert all(method == method.upper() and path.startswith("/") for _tag, method, path in routes)
    tags = [tag for tag, _method, _path in routes]
    assert tags == sorted(tags)

    declared = discovery.modality_discovery()
    assert set(tags) == {tag for tag, decl in declared.items() if decl.get("routes")}
    assert len(routes) == sum(len(decl.get("routes", ())) for decl in declared.values())
    inference = {(ep.modality, ep.method, ep.path) for ep in endpoint_universe() if ep.modality}
    assert inference == set(routes)


def test_universe_is_memoized_until_discovery_is_rescanned():
    first = endpoint_universe()
    assert endpoint_universe() is first
    scope = parse_scope("modality:audio/speech | discovery")
    reachable = scope.evaluate()
    assert scope.evaluate() is reachable

    discovery._reset_model_optional_paths_cache()
    second = endpoint_universe()
    assert second is not first
    assert second == first
    assert scope.evaluate() == reachable


def test_classify_maps_templated_requests_to_canonical_u_elements():
    universe = frozenset(endpoint_universe())
    for ep in universe:
        assert classify_endpoint(ep.method, ep.path) == ep

    voice = classify_endpoint("GET", "/v1/audio/speech/voices/narrator")
    assert voice in universe
    assert (voice.path, voice.group, voice.modality) == (
        "/v1/audio/speech/voices/{name}",
        "inference",
        "audio/speech",
    )
    put = classify_endpoint("PUT", "/v1/audio/speech")
    assert (put.group, put.modality) == ("inference", "audio/speech")
    assert classify_endpoint("GET", "/v1/admin/unlisted").group == "admin"
    assert classify_endpoint("GET", "/v1/models/kokoro-82m").group == "discovery"
    assert classify_endpoint("GET", "/nowhere").group == "inference"


def test_classify_prefers_the_most_literal_template_then_the_earliest(monkeypatch):
    index = auth._build_universe_index([
        ("m/wide", "GET", "/x/{a}/{b}"),
        ("m/tail", "GET", "/x/{a}/tail"),
        ("m/head", "GET", "/x/head/{b}"),
        ("m/post", "POST", "/x/{a}/{b}"),
        ("m/exact", "GET", "/x/head/tail"),
    ])
    monkeypatch.setattr(auth, "_universe_index", lambda: index)

    def modality(method, path):
        return classify_endpoint(method, path).modality

    assert modality("GET", "/x/head/tail") == "m/exact"
    assert modality("GET", "/x/one/tail") == "m/tail"
    assert modality("GET", "/x/head/two") == "m/head"
    assert modality("GET", "/x/one/two") == "m/wide"
    assert modality("POST", "/x/one/tail") == "m/post"
    assert modality("DELETE", "/x/one/tail") == "m/tail"
    assert modality("DELETE", "/x/one/two") == "m/wide"
    assert modality("DELETE", "/x/head/tail") == "m/exact"
    assert classify_endpoint("GET", "/x/one").group == "inference"
    assert classify_endpoint("GET", "/x/one").modality is None


def test_query_string_vs_routed_path_handling():
    ep = classify_endpoint("GET", "/v1/models?limit=5")
    assert (ep.path, ep.group) == ("/v1/models", "discovery")
    assert parse_scope("GET /v1/models").matches(ep)

    any_voice = parse_scope("GET /v1/audio/speech/voices/{name}")
    for name in ("a?b", "a?", "a ", " a", "a#b", "a%3Fb"):
        routed_ep = classify_endpoint("GET", f"/v1/audio/speech/voices/{name}", routed=True)
        assert routed_ep.path == "/v1/audio/speech/voices/{name}"
        assert (routed_ep.group, routed_ep.modality) == ("inference", "audio/speech")
        assert any_voice.matches(routed_ep), name
    # A literal '?' in a routed path does not match /v1/models.
    assert not parse_scope("GET /v1/models").matches(
        classify_endpoint("GET", "/v1/models?limit=5", routed=True)
    )
    assert classify_endpoint("GET", "/v1/models/", routed=True).path == "/v1/models"
    assert classify_endpoint("GET", "/", routed=True).path == "/"
    assert classify_endpoint("GET", "", routed=True).path == "/"


# --- Policy cache & constant-time auth --------------------------------------


def _write_tokens(path, tokens):
    path.write_text(yaml.safe_dump({"tokens": tokens}), encoding="utf-8")


def test_policy_is_reused_until_an_input_changes(tmp_path, monkeypatch):
    first = load_policy()
    assert load_policy() is first

    tokens_file = tmp_path / "tokens.yaml"
    _write_tokens(tokens_file, [{"name": "a", "secret": "secret-a", "scope": "discovery"}])
    with_file = load_policy()
    assert with_file is not first
    assert [t.name for t in with_file.tokens] == ["a"]
    assert load_policy() is with_file

    _write_tokens(tokens_file, [{"name": "b", "secret": "secret-b", "scope": "inference"}])
    edited = load_policy()
    assert [t.name for t in edited.tokens] == ["b"]
    assert edited.authenticate("Bearer secret-a").kind == "invalid"
    assert edited.authenticate("Bearer secret-b").name == "b"

    monkeypatch.setenv("MUSE_TOKEN", "root-secret")
    with_root = load_policy()
    assert with_root is not edited
    assert with_root.authenticate("Bearer root-secret").is_universal()
    monkeypatch.delenv("MUSE_TOKEN")
    assert load_policy().authenticate("Bearer root-secret").kind == "invalid"

    tokens_file.unlink()
    assert load_policy().tokens == ()


def test_anonymous_scope_setting_reaches_a_cached_policy(monkeypatch):
    closed = load_policy()
    assert closed.anonymous_scope.is_empty()
    assert not closed.anonymous_scope.matches(classify_endpoint("POST", "/v1/audio/speech"))
    assert not closed.anonymous_scope.matches(classify_endpoint("GET", "/status"))

    monkeypatch.setenv("MUSE_ANONYMOUS_SCOPE", "discovery | telemetry")
    opened = load_policy()
    assert opened.anonymous_scope.matches(classify_endpoint("GET", "/status"))
    assert not opened.anonymous_scope.matches(classify_endpoint("POST", "/v1/audio/speech"))


def test_a_policy_that_fails_to_build_is_not_cached(tmp_path):
    good = load_policy()
    tokens_file = tmp_path / "tokens.yaml"
    tokens_file.write_text("tokens:\n  - name: broken\n    secret: s\n", encoding="utf-8")
    for _ in range(2):
        with pytest.raises(ScopeSyntaxError):
            load_policy()
    _write_tokens(tokens_file, [{"name": "ok", "secret": "s", "scope": "discovery"}])
    fixed = load_policy()
    assert fixed is not good
    assert [t.name for t in fixed.tokens] == ["ok"]


def test_policy_cache_is_per_auth_db(tmp_path):
    default = load_policy()
    other_db = AuthDB(tmp_path / "other.db")
    try:
        other = load_policy(auth_db=other_db)
        assert other is not default
        assert other.auth_db is other_db
        assert load_policy().auth_db is get_auth_db()
    finally:
        other_db.close()


def _static(name: str, secret: str, scope: str = "discovery") -> TokenSpec:
    return TokenSpec(
        token_id=f"tok_{name}", name=name, scope=parse_scope(scope),
        secret_sha256=hash_token(secret), source="file",
    )


@pytest.mark.parametrize("bearer", ["secret-0", "secret-7", "not-a-token"])
def test_credential_is_hashed_once_and_compared_with_every_static_token(
    tmp_path, monkeypatch, bearer,
):
    store = AuthDB(tmp_path / "auth.db")
    try:
        policy = AuthPolicy(
            anonymous_scope=parse_scope("discovery"),
            tokens=[_static(f"t{i}", f"secret-{i}") for i in range(8)],
            auth_db=store,
        )
        parent = policy.authenticate("Bearer secret-0")
        for _ in range(5):
            store.derive(parent, parse_scope("discovery"))

        hashed: list[str] = []
        compared: list[tuple[bytes, bytes]] = []
        real_hash, real_compare = auth.hash_token, auth.secrets.compare_digest
        monkeypatch.setattr(auth, "hash_token", lambda raw: hashed.append(raw) or real_hash(raw))
        monkeypatch.setattr(
            auth.secrets, "compare_digest",
            lambda a, b: compared.append((a, b)) or real_compare(a, b),
        )
        principal = policy.authenticate(f"Bearer {bearer}")

        assert principal.kind == ("invalid" if bearer == "not-a-token" else "token")
        assert hashed == [bearer, bearer]
        assert len(compared) == 8
        assert all(
            isinstance(a, bytes) and isinstance(b, bytes) and len(a) == len(b) == 71
            for a, b in compared
        )
    finally:
        store.close()


def test_last_unexpired_token_wins_when_two_share_a_secret(tmp_path):
    store = AuthDB(tmp_path / "auth.db")
    try:
        policy = AuthPolicy(
            anonymous_scope=parse_scope("discovery"),
            tokens=[
                _static("first", "shared", "discovery"),
                _static("second", "shared", "*"),
                TokenSpec(
                    token_id="tok_expired", name="expired", scope=UNIVERSAL,
                    secret_sha256=hash_token("shared"), source="file", expires_at=1.0,
                ),
            ],
            auth_db=store,
        )
        assert policy.authenticate("Bearer shared").name == "second"
        assert policy.authenticate("Bearer ").kind == "invalid"
    finally:
        store.close()


def test_derived_token_expiry_and_revocation_still_end_a_match(tmp_path):
    store = AuthDB(tmp_path / "auth.db")
    try:
        parent = Principal(id="tok_p", name="p", kind="token", scope=UNIVERSAL)
        raw, spec = store.derive(parent, parse_scope("discovery"), ttl_seconds=60, now=1000.0)
        assert store.match(raw, now=1001.0) == spec
        assert store.match(raw, now=1061.0) is None
        raw2, spec2 = store.derive(parent, parse_scope("discovery"))
        assert store.match(raw2) == spec2
        assert store.revoke(spec2.token_id) == [spec2.token_id]
        assert store.match(raw2) is None
        assert store.match("") is None
    finally:
        store.close()


def test_universal_token_is_a_sensitive_setting_readable_from_env_or_file(tmp_path, monkeypatch):
    assert config.SETTINGS_BY_KEY["auth.token"].env == "MUSE_TOKEN"
    assert config.SENSITIVE_ENV == frozenset({"MUSE_TOKEN"})

    monkeypatch.setenv("MUSE_TOKEN", "env-root")
    assert load_policy().authenticate("Bearer env-root").is_universal()
    monkeypatch.delenv("MUSE_TOKEN")

    cfg = tmp_path / "config.yaml"
    cfg.write_text("auth:\n  token: file-root\n", encoding="utf-8")
    monkeypatch.setenv("MUSE_CONFIG", str(cfg))
    config.reset_config()
    assert load_policy().authenticate("Bearer file-root").is_universal()
    assert EMPTY.is_empty()


def test_tokens_file_setting_locates_the_policy_file(tmp_path, monkeypatch):
    elsewhere = tmp_path / "elsewhere.yaml"
    _write_tokens(elsewhere, [{"name": "moved", "secret": "s", "scope": "discovery"}])
    monkeypatch.setenv("MUSE_AUTH_TOKENS_FILE", str(elsewhere))
    assert load_policy().authenticate("Bearer s").name == "moved"
