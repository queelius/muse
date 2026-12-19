"""Scope questions about routes as a whole, and the caches on the auth path.

A scope decides one concrete request exactly (`matches`). Questions about the
scope as a set are asked route by route over `U`, where a templated route such
as `/v1/audio/speech/voices/{name}` stands for many request paths. A route
pattern can grant all of them, none, or some, so `cover` is three-valued, and
the set queries must never claim more than holds for every request.
"""
from __future__ import annotations

import itertools
import random

import pytest
import yaml

from muse.core import auth, config, discovery
from muse.core.auth import (
    COVER_FULL,
    COVER_NONE,
    COVER_PARTIAL,
    UNIVERSAL,
    AuthPolicy,
    DerivedTokenStore,
    Endpoint,
    Principal,
    ScopeSyntaxError,
    TokenSpec,
    classify_endpoint,
    endpoint_universe,
    get_derived_store,
    hash_token,
    load_policy,
    parse_scope,
    reset_policy_cache,
)

VOICE = "/v1/audio/speech/voices/{name}"
STEP_OUTPUT = "/v1/batches/{batch_id}/steps/{step_id}/output"


@pytest.fixture(autouse=True)
def _clean_auth_and_config(monkeypatch, tmp_path):
    for env_key in (
        "MUSE_TOKEN",
        "MUSE_ADMIN_TOKEN",
        "MUSE_INFERENCE_TOKEN",
        "MUSE_TELEMETRY_REQUIRE_AUTH",
        "MUSE_AUTH_TOKENS_FILE",
        "MUSE_CATALOG_DIR",
        "MUSE_CONFIG",
    ):
        monkeypatch.delenv(env_key, raising=False)
    monkeypatch.setenv("MUSE_CATALOG_DIR", str(tmp_path))
    config.reset_config()
    reset_policy_cache()
    get_derived_store().clear()
    yield
    config.reset_config()
    reset_policy_cache()
    get_derived_store().clear()


def _route(method: str, path: str) -> Endpoint:
    ep = auth._universe_index().exact[(method, path)]
    assert ep.path == path
    return ep


# --- one route pattern against one route -----------------------------------


@pytest.mark.parametrize(
    ("pattern", "route", "expected"),
    [
        # A route without parameters is granted or not; never in part.
        ("/v1/audio/speech", "/v1/audio/speech", COVER_FULL),
        ("/v1/audio/*", "/v1/audio/speech", COVER_FULL),
        ("/v1/audio/speec?", "/v1/audio/speech", COVER_FULL),
        ("/v1/images/*", "/v1/audio/speech", COVER_NONE),
        # The template itself, or a glob over it, grants every path under it.
        (VOICE, VOICE, COVER_FULL),
        ("/v1/audio/speech/voices/{other_name}", VOICE, COVER_FULL),
        ("/v1/audio/speech/voices*", VOICE, COVER_FULL),
        ("/v1/audio/speech/voices/*", VOICE, COVER_FULL),
        ("/v1/audio/speech/voices/?*", VOICE, COVER_FULL),
        ("/v1/*", VOICE, COVER_FULL),
        ("/v1/batches/{batch_id}/*", STEP_OUTPUT, COVER_FULL),
        ("/v1/batches/*/steps/*/output", STEP_OUTPUT, COVER_FULL),
        # One name, a name prefix, a fixed length: some paths, not all.
        ("/v1/audio/speech/voices/narrator", VOICE, COVER_PARTIAL),
        ("/v1/audio/speech/voices/n*", VOICE, COVER_PARTIAL),
        ("/v1/audio/speech/voices/???", VOICE, COVER_PARTIAL),
        ("/v1/audio/*/narrator", VOICE, COVER_PARTIAL),
        ("/v1/batches/abc/steps/{step_id}/output", STEP_OUTPUT, COVER_PARTIAL),
        # No path in common.
        ("/v1/audio/speech/voices", VOICE, COVER_NONE),
        ("/v1/audio/speech/voices/a/b", VOICE, COVER_NONE),
        ("/v1/audio/speech/voices/*/extra", VOICE, COVER_NONE),
        ("/v1/batches/{batch_id}/*", "/v1/batches/{batch_id}", COVER_NONE),
        ("/v1/images/*", VOICE, COVER_NONE),
        # A bracket class is not analysed: it can only be partial, unless the
        # literal prefixes already rule out any shared path.
        ("/v1/audio/speech/voices/[a-m]*", VOICE, COVER_PARTIAL),
        ("/v1/audio/speech/voices/[a-z]", VOICE, COVER_PARTIAL),
        ("/v1/images/[a-m]*", VOICE, COVER_NONE),
    ],
)
def test_path_cover(pattern, route, expected):
    assert auth._path_cover(pattern, route) == expected


def test_pattern_too_long_to_analyse_is_partial_not_guessed():
    long_glob = "/v1/audio/speech/voices/" + "a*" * 200
    assert len(long_glob) > auth._MAX_ANALYSED_PATTERN
    assert auth._path_cover(long_glob, VOICE) == COVER_PARTIAL
    assert auth._path_cover("/v1/images/" + "a*" * 200, VOICE) == COVER_NONE


_VALUES = ["a", "n", "x", "na", "an", "abc", "narrator", "x-1", "{name}", "a.b"]


def _instances(route_path: str):
    """Concrete request paths a templated route stands for (a sample)."""
    segs = route_path.split("/")
    slots = [i for i, seg in enumerate(segs) if auth._is_template_segment(seg)]
    for combo in itertools.product(_VALUES, repeat=len(slots)):
        out = list(segs)
        for slot, value in zip(slots, combo):
            out[slot] = value
        yield "/".join(out)


def _random_pattern(rng: random.Random, route_path: str) -> str:
    """A pattern likely to interact with the route: one of its concrete paths
    with characters turned into wildcards, segments into parameters, or a
    tail cut off behind a `*`."""
    base = rng.choice(list(_instances(route_path)))
    segs = base.split("/")
    for i in range(1, len(segs)):
        roll = rng.random()
        if roll < 0.15:
            segs[i] = "{p}"
        elif roll < 0.30:
            segs[i] = "*"
        elif roll < 0.50 and segs[i]:
            cut = rng.randrange(len(segs[i]) + 1)
            segs[i] = segs[i][:cut] + rng.choice(["*", "?", "?*", "*?"]) + segs[i][cut + 1:]
    pattern = "/".join(segs)
    if rng.random() < 0.2:
        pattern = pattern[: rng.randrange(1, len(pattern) + 1)] + "*"
    return pattern


@pytest.mark.parametrize("route_path", [VOICE, STEP_OUTPUT, "/v1/admin/models/{model_id}/enable"])
def test_path_cover_never_overclaims_against_the_request_matcher(route_path):
    """`cover` and `matches` are two readings of one pattern. Whatever `cover`
    asserts about a whole route must hold for each request path under it."""
    rng = random.Random(20261214)
    instances = list(_instances(route_path))
    seen = {COVER_NONE: 0, COVER_PARTIAL: 0, COVER_FULL: 0}
    for _ in range(1500):
        pattern = _random_pattern(rng, route_path)
        cover = auth._path_cover(pattern, route_path)
        seen[cover] += 1
        matched = [auth._path_matches(pattern, inst) for inst in instances]
        if cover == COVER_FULL:
            assert all(matched), (pattern, route_path)
        elif cover == COVER_NONE:
            assert not any(matched), (pattern, route_path)
        if any(matched):
            assert cover != COVER_NONE, (pattern, route_path)
        if not all(matched):
            assert cover != COVER_FULL, (pattern, route_path)
    # The generator must actually exercise all three answers.
    assert all(count > 20 for count in seen.values()), seen


# --- compound scopes: never claim more than every request supports ---------


_SCOPES = [
    "GET /v1/audio/speech/voices/narrator",
    "GET /v1/audio/speech/voices/narrator | GET /v1/audio/speech/voices/other",
    "GET /v1/audio/speech/voices/narrator & GET /v1/audio/speech/voices/other",
    "~(GET /v1/audio/speech/voices/narrator)",
    "* - GET /v1/audio/speech/voices/narrator",
    "GET /v1/audio/speech/voices/narrator | ~(GET /v1/audio/speech/voices/{name})",
    "inference - /v1/audio/speech/voices/n*",
    "(discovery | modality:audio/*) & ~(/v1/audio/*/narrator)",
    "/v1/batches/{batch_id}/* - GET /v1/batches/abc/steps/{step_id}/output",
    "modality:audio/speech & GET",
    "* - admin - auth",
]


@pytest.mark.parametrize("expr", _SCOPES)
def test_scope_cover_never_overclaims_on_any_route(expr):
    scope = parse_scope(expr)
    for route in endpoint_universe():
        cover = scope.cover(route)
        if not auth._is_templated(route.path):
            # Exact: one request path, so the route is granted or it is not.
            assert cover == (COVER_FULL if scope.matches(route) else COVER_NONE)
            continue
        allowed = [
            scope.matches(classify_endpoint(route.method, inst))
            for inst in _instances(route.path)
        ]
        if cover == COVER_FULL:
            assert all(allowed), (expr, route)
        elif cover == COVER_NONE:
            assert not any(allowed), (expr, route)


def test_two_names_under_one_route_are_not_subsets_of_each_other():
    narrator = parse_scope("GET /v1/audio/speech/voices/narrator")
    other = parse_scope("GET /v1/audio/speech/voices/other")
    assert not narrator.is_subset_of(other)
    assert not other.is_subset_of(narrator)
    # ...while containment that follows from the expression's shape is kept.
    assert narrator.is_subset_of(narrator)
    assert (narrator & other).is_subset_of(narrator)
    assert (narrator - other).is_subset_of(narrator)
    assert narrator.is_subset_of(parse_scope("GET /v1/audio/speech/voices/{name}"))
    assert narrator.is_subset_of(parse_scope("modality:audio/speech"))
    assert not parse_scope("modality:audio/speech").is_subset_of(narrator)


def test_derived_scope_is_a_subset_of_a_partially_scoped_parent():
    """A child of a parent that holds one voice: narrower than the parent,
    provably inside it, and never wider than what was asked for."""
    store = DerivedTokenStore()
    parent = Principal(
        id="tok_parent", name="parent", kind="token",
        scope=parse_scope("discovery | GET /v1/audio/speech/voices/narrator"),
    )
    requested = parse_scope("modality:audio/speech")
    _raw, spec = store.derive(parent, requested)
    child = spec.scope
    assert child != parent.scope and child != requested
    assert child.is_subset_of(parent.scope)
    assert child.is_subset_of(requested)
    assert not parent.scope.is_subset_of(child)
    narrator = classify_endpoint("GET", "/v1/audio/speech/voices/narrator")
    assert child.matches(narrator)
    # Not the parent's other grants, and nothing the parent lacks.
    assert parent.scope.matches(classify_endpoint("GET", "/v1/models"))
    assert not child.matches(classify_endpoint("GET", "/v1/models"))
    assert not child.matches(classify_endpoint("GET", "/v1/audio/speech/voices/other"))
    assert not child.matches(classify_endpoint("POST", "/v1/audio/speech"))

    # A grandchild is inside both ancestors, by the same reasoning.
    child_principal = Principal(id=spec.token_id, name="child", kind="token", scope=child)
    _raw2, spec2 = store.derive(child_principal, parse_scope("GET"))
    assert spec2.scope.is_subset_of(child)
    assert spec2.scope.is_subset_of(parent.scope)
    assert spec2.scope.matches(narrator)


def test_a_scope_that_denies_a_request_is_never_universal():
    scope = parse_scope(
        "GET /v1/audio/speech/voices/narrator | ~(GET /v1/audio/speech/voices/{name})"
    )
    other = classify_endpoint("GET", "/v1/audio/speech/voices/other")
    assert not scope.matches(other)
    assert not scope.is_universal()
    assert not scope.is_universal(frozenset(endpoint_universe()))
    assert not parse_scope("* - GET /v1/audio/speech/voices/narrator").is_universal()
    assert not parse_scope("~(/v1/audio/*/narrator)").is_universal()

    assert UNIVERSAL.is_universal()
    assert parse_scope("discovery | inference | batches | telemetry | admin | auth").is_universal()
    assert parse_scope("GET | POST | PUT | PATCH | DELETE").is_universal()


def test_universal_principal_checks_follow_the_scope():
    partial = Principal(
        id="p", name="p", kind="token",
        scope=parse_scope(
            "GET /v1/audio/speech/voices/narrator | ~(GET /v1/audio/speech/voices/{name})"
        ),
    )
    assert not partial.is_universal()
    assert Principal(id="r", name="r", kind="token", scope=UNIVERSAL).is_universal()


def test_partial_route_is_reachable_and_reported_as_partial():
    scope = parse_scope("GET /v1/audio/speech/voices/narrator")
    voice = _route("GET", VOICE)
    assert scope.cover(voice) == COVER_PARTIAL
    assert scope.overlaps(voice)
    assert scope.evaluate() == {voice}
    assert scope.partial() == {voice}
    assert not scope.is_empty()
    # The same answers for an explicitly passed universe.
    universe = frozenset(endpoint_universe())
    assert scope.evaluate(universe) == {voice}
    assert scope.partial(universe) == {voice}
    assert not parse_scope("GET /v1/audio/speech/voices/{name}").partial()


def test_cross_segment_glob_reaches_the_route_it_can_grant():
    scope = parse_scope("/v1/audio/*/narrator")
    assert scope.matches(classify_endpoint("GET", "/v1/audio/speech/voices/narrator"))
    assert _route("GET", VOICE) in scope.evaluate()
    assert not scope.is_empty()


def test_braces_in_a_request_path_are_literal_characters():
    """A request for the path spelled `.../voices/{name}` is a request for a
    voice with that odd name, not for every voice."""
    literal = classify_endpoint("GET", "/v1/audio/speech/voices/{name}")
    assert not parse_scope("GET /v1/audio/speech/voices/narrator").matches(literal)
    assert not Principal(
        id="p", name="p", kind="token",
        scope=parse_scope("POST /v1/admin/models/kokoro-82m/disable"),
    ).allows(classify_endpoint("POST", "/v1/admin/models/{model_id}/disable"))
    # A scope that grants the whole route still grants it.
    assert parse_scope("GET /v1/audio/speech/voices/{name}").matches(literal)
    assert parse_scope("GET /v1/audio/speech/voices*").matches(literal)


def test_may_use_is_the_route_level_question():
    principal = Principal(
        id="p", name="p", kind="token",
        scope=parse_scope("GET /v1/audio/speech/voices/narrator"),
    )
    assert principal.may_use(_route("GET", VOICE))
    assert not principal.may_use(_route("DELETE", VOICE))
    assert not principal.may_use(_route("POST", "/v1/audio/speech"))
    assert principal.allows(classify_endpoint("GET", "/v1/audio/speech/voices/narrator"))
    assert not principal.allows(classify_endpoint("GET", "/v1/audio/speech/voices/other"))


def test_scoped_discovery_keeps_a_route_the_caller_can_partly_use():
    from muse.cli_impl.gateway import _filter_capabilities_for_principal

    doc = {
        "modalities": [
            {
                "modality": "audio/speech",
                "routes": [
                    {"method": "POST", "path": "/v1/audio/speech"},
                    {"method": "GET", "path": VOICE},
                    {"method": "DELETE", "path": VOICE},
                ],
            },
            {
                "modality": "audio/transcription",
                "routes": [{"method": "POST", "path": "/v1/audio/transcriptions"}],
            },
        ],
        "models": [
            {"id": "kokoro-82m", "modality": "audio/speech"},
            {"id": "whisper-base", "modality": "audio/transcription"},
        ],
        "server": {"links": {}},
    }
    principal = Principal(
        id="p", name="p", kind="token",
        scope=parse_scope("discovery | GET /v1/audio/speech/voices/narrator"),
    )
    out = _filter_capabilities_for_principal(doc, principal)
    assert [m["modality"] for m in out["modalities"]] == ["audio/speech"]
    assert out["modalities"][0]["routes"] == [{"method": "GET", "path": VOICE}]
    assert [m["id"] for m in out["models"]] == ["kokoro-82m"]


# --- the universe is built once per discovery scan -------------------------


def test_modality_routes_is_one_immutable_projection_of_discovery():
    routes = discovery.modality_routes()
    assert isinstance(routes, tuple)
    assert routes is discovery.modality_routes()  # one object per scan, never a copy
    assert ("audio/speech", "POST", "/v1/audio/speech") in routes
    assert ("audio/speech", "GET", "/v1/audio/speech/voices/{name}") in routes
    assert all(method == method.upper() and path.startswith("/") for _tag, method, path in routes)
    tags = [tag for tag, _method, _path in routes]
    assert tags == sorted(tags)

    declared = discovery.modality_discovery()
    assert set(tags) == {tag for tag, decl in declared.items() if decl.get("routes")}
    assert len(routes) == sum(len(decl.get("routes", ())) for decl in declared.values())
    # The universe is exactly the static endpoints plus these routes.
    inference = {(ep.modality, ep.method, ep.path) for ep in endpoint_universe() if ep.modality}
    assert inference == set(routes)


def test_universe_is_memoized_until_discovery_is_rescanned():
    first = endpoint_universe()
    assert endpoint_universe() is first
    scope = parse_scope("modality:audio/speech | discovery")
    reachable = scope.evaluate()
    assert scope._masks() is scope._masks()

    discovery._reset_model_optional_paths_cache()
    second = endpoint_universe()
    assert second is not first
    assert second == first
    # Cached answers follow the new scan rather than the stale index.
    assert scope._masks()[0] is auth._universe_index()
    assert scope.evaluate() == reachable


def test_classify_matches_a_scan_of_the_universe():
    """The indexed classifier agrees with the definition: exact match, then
    the same-method template with the most literal segments, then any method."""
    universe = endpoint_universe()
    for ep in universe:
        got = classify_endpoint(ep.method, ep.path)
        assert (got.method, got.path, got.group, got.modality) == (
            ep.method, ep.path, ep.group, ep.modality,
        )
        if auth._is_templated(ep.path):
            for inst in list(_instances(ep.path))[:4]:
                concrete = classify_endpoint(ep.method, inst)
                assert concrete.group == ep.group
                assert concrete.path == inst
    # Another method on a known path keeps the path's group and modality.
    put = classify_endpoint("PUT", "/v1/audio/speech")
    assert (put.group, put.modality) == ("inference", "audio/speech")
    voice = classify_endpoint("GET", "/v1/audio/speech/voices/narrator")
    assert (voice.group, voice.modality) == ("inference", "audio/speech")
    assert classify_endpoint("GET", "/v1/admin/unlisted").group == "admin"
    assert classify_endpoint("GET", "/v1/models/kokoro-82m").group == "discovery"
    assert classify_endpoint("GET", "/nowhere").group == "inference"


def test_classify_prefers_the_most_literal_template_then_the_earliest(monkeypatch):
    """`U` has no two templates matching one path today, so the tie-break is
    exercised on a small universe that does."""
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

    assert modality("GET", "/x/head/tail") == "m/exact"       # exact beats any template
    assert modality("GET", "/x/one/tail") == "m/tail"         # more literal segments win
    assert modality("GET", "/x/head/two") == "m/head"
    assert modality("GET", "/x/one/two") == "m/wide"
    assert modality("POST", "/x/one/tail") == "m/post"        # the method's own template first
    assert modality("DELETE", "/x/one/tail") == "m/tail"      # then any method, most literal
    assert modality("DELETE", "/x/one/two") == "m/wide"       # a tie goes to the earliest
    assert modality("DELETE", "/x/head/tail") == "m/exact"
    assert classify_endpoint("GET", "/x/one").group == "inference"
    assert classify_endpoint("GET", "/x/one").modality is None


# --- the policy is built once per change of its inputs ---------------------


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

    monkeypatch.setenv("MUSE_ADMIN_TOKEN", "admin-secret")
    with_admin = load_policy()
    assert with_admin is not edited
    assert with_admin.authenticate("Bearer admin-secret").is_universal()
    monkeypatch.delenv("MUSE_ADMIN_TOKEN")
    assert load_policy().authenticate("Bearer admin-secret").kind == "invalid"

    tokens_file.unlink()
    assert load_policy().tokens == ()


def test_inference_token_and_telemetry_setting_reach_a_cached_policy(monkeypatch):
    open_policy = load_policy()
    assert open_policy.anonymous_scope.matches(classify_endpoint("POST", "/v1/audio/speech"))
    assert not open_policy.anonymous_scope.matches(classify_endpoint("GET", "/status"))

    monkeypatch.setenv("MUSE_INFERENCE_TOKEN", "inf-secret")
    closed = load_policy()
    assert not closed.anonymous_scope.matches(classify_endpoint("POST", "/v1/audio/speech"))

    monkeypatch.setenv("MUSE_TELEMETRY_REQUIRE_AUTH", "false")
    assert load_policy().anonymous_scope.matches(classify_endpoint("GET", "/status"))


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


def test_policy_cache_is_per_derived_store():
    default = load_policy()
    other_store = DerivedTokenStore()
    other = load_policy(derived_store=other_store)
    assert other is not default
    assert other.derived_store is other_store
    assert load_policy().derived_store is get_derived_store()


# --- one hash per request, every token still compared ----------------------


def _static(name: str, secret: str, scope: str = "discovery") -> TokenSpec:
    return TokenSpec(
        token_id=f"tok_{name}", name=name, scope=parse_scope(scope),
        secret_sha256=hash_token(secret), source="file",
    )


@pytest.mark.parametrize("bearer", ["secret-0", "secret-7", "not-a-token"])
def test_credential_is_hashed_once_and_compared_with_every_token(monkeypatch, bearer):
    store = DerivedTokenStore()
    policy = AuthPolicy(
        anonymous_scope=parse_scope("discovery"),
        trusted_scope=UNIVERSAL,
        tokens=[_static(f"t{i}", f"secret-{i}") for i in range(8)],
        derived_store=store,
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
    # Hashed once for the static tokens and once for the derived store,
    # however many tokens there are.
    assert hashed == [bearer, bearer]
    # No early exit: the comparison count does not depend on which token
    # (if any) matched, and every operand is a fixed-length digest.
    assert len(compared) == 8 + 5
    assert all(
        isinstance(a, bytes) and isinstance(b, bytes) and len(a) == len(b) == 71
        for a, b in compared
    )


def test_last_unexpired_token_wins_when_two_share_a_secret():
    policy = AuthPolicy(
        anonymous_scope=parse_scope("discovery"),
        trusted_scope=UNIVERSAL,
        tokens=[
            _static("first", "shared", "discovery"),
            _static("second", "shared", "*"),
            TokenSpec(
                token_id="tok_expired", name="expired", scope=UNIVERSAL,
                secret_sha256=hash_token("shared"), source="file", expires_at=1.0,
            ),
        ],
        derived_store=DerivedTokenStore(),
    )
    assert policy.authenticate("Bearer shared").name == "second"
    assert policy.authenticate("Bearer ").kind == "invalid"


def test_derived_token_expiry_and_revocation_still_end_a_match():
    store = DerivedTokenStore()
    parent = Principal(id="tok_p", name="p", kind="token", scope=UNIVERSAL)
    raw, spec = store.derive(parent, parse_scope("discovery"), ttl_seconds=60, now=1000.0)
    assert store.match(raw, now=1001.0) is spec
    assert store.match(raw, now=1061.0) is None
    raw2, spec2 = store.derive(parent, parse_scope("discovery"))
    assert store.match(raw2) is spec2
    assert store.revoke(spec2.token_id) == [spec2.token_id]
    assert store.match(raw2) is None
    assert store.match("") is None


# --- `?` is a wildcard in a pattern and a separator in a request -----------


def test_question_mark_in_a_route_pattern_is_the_one_character_wildcard():
    scope = parse_scope("GET /v1/audio/speech/voices/???")
    assert scope.raw == "GET /v1/audio/speech/voices/???"
    assert parse_scope(scope.raw).raw == scope.raw
    assert scope.matches(classify_endpoint("GET", "/v1/audio/speech/voices/abc"))
    assert not scope.matches(classify_endpoint("GET", "/v1/audio/speech/voices/abcd"))
    # Not the list route, which a pattern cut off at the `?` would have granted.
    assert not scope.matches(classify_endpoint("GET", "/v1/audio/speech/voices"))
    assert scope.evaluate() == {_route("GET", VOICE)}


def test_query_string_is_not_part_of_a_request_path():
    ep = classify_endpoint("GET", "/v1/models?limit=5")
    assert (ep.path, ep.group) == ("/v1/models", "discovery")
    assert parse_scope("GET /v1/models").matches(ep)


def test_a_routed_path_is_taken_character_for_character():
    """The router has already split off the query, so `?` and spaces in a
    routed path belong to the name. A scope for voice `a` must not cover a
    request the handler will serve as voice `a?b` or `a `."""
    one_voice = parse_scope("GET /v1/audio/speech/voices/a")
    any_voice = parse_scope("GET /v1/audio/speech/voices/{name}")
    assert one_voice.matches(classify_endpoint("GET", "/v1/audio/speech/voices/a", routed=True))
    for name in ("a?b", "a?", "a ", " a", "a\t", "a#b", "a%3Fb"):
        ep = classify_endpoint("GET", f"/v1/audio/speech/voices/{name}", routed=True)
        assert ep.path == f"/v1/audio/speech/voices/{name}"
        assert (ep.group, ep.modality) == ("inference", "audio/speech")
        assert not one_voice.matches(ep), name
        assert any_voice.matches(ep), name
    # A trailing slash is the only thing dropped.
    assert classify_endpoint("GET", "/v1/models/", routed=True).path == "/v1/models"
    assert classify_endpoint("GET", "/", routed=True).path == "/"
    assert classify_endpoint("GET", "", routed=True).path == "/"


# --- bracket classes: matched at request time, never analysed --------------


@pytest.mark.parametrize(
    ("pattern", "path", "expected"),
    [
        # A class beside a `{param}` piece.
        ("/v1/batches/{batch_id}/steps/[0-9]*/output", "/v1/batches/b1/steps/7/output", True),
        ("/v1/batches/{batch_id}/steps/[0-9]*/output", "/v1/batches/b1/steps/x/output", False),
        ("/v1/batches/{batch_id}/steps/[!0-9]*/output", "/v1/batches/b1/steps/x/output", True),
        ("/v1/batches/{batch_id}/steps/[!0-9]*/output", "/v1/batches/b1/steps/7/output", False),
        ("/v1/batches/{batch_id}/[]x]", "/v1/batches/b1/]", True),
        # A `{param}` piece is one non-empty segment.
        ("/v1/batches/{batch_id}/steps/[0-9]*/output", "/v1/batches/a/b/steps/7/output", False),
        ("/v1/batches/{batch_id}/steps/[0-9]*/output", "/v1/batches//steps/7/output", False),
        # An unclosed bracket is a literal character.
        ("/v1/batches/{batch_id}/[abc", "/v1/batches/b1/[abc", True),
        ("/v1/batches/{batch_id}/[abc", "/v1/batches/b1/a", False),
        # A class that is not a valid range leaves the pattern matching only
        # its own spelling, never more.
        ("/v1/batches/{batch_id}/[z-a]", "/v1/batches/{batch_id}/[z-a]", True),
        ("/v1/batches/{batch_id}/[z-a]", "/v1/batches/b1/z", False),
        ("/v1/batches/{batch_id}/[z-a]", "/v1/batches/b1/[z-a]", False),
        # Without a `{param}` the pattern is an fnmatch glob.
        ("/v1/audio/speech/voices/[a-m]*", "/v1/audio/speech/voices/kai", True),
        ("/v1/audio/speech/voices/[a-m]*", "/v1/audio/speech/voices/zed", False),
        # A pattern matches the whole path, every character of it, and a
        # segment may hold any character but `/`.
        ("/v1/batches/{batch_id}", "/v1/batches/b\n1", True),
        ("/v1/batches/{batch_id}", "/v1/batches/b1/extra", False),
        ("/v1/batches/{batch_id}/*", "/v1/batches/b1/x\ny", True),
        ("/v1/audio/speech", "/v1/audio/speech\nx", False),
        ("/v1/audio/speech", "/v1/audio/speech\n", False),
        ("/v1/audio/speech", "/v1/audio/speech ", False),
        ("/v1/audio/speech", " /v1/audio/speech", False),
        ("/v1/audio/speech/voices/a", "/v1/audio/speech/voices/a?b", False),
        ("/v1/audio/speech/voices/a?b", "/v1/audio/speech/voices/a?b", True),
        # Only the trailing slash is not part of the name.
        ("/v1/audio/speech", "/v1/audio/speech/", True),
    ],
)
def test_bracket_and_template_patterns_at_request_time(pattern, path, expected):
    assert auth._path_matches(pattern, path) is expected


def test_bracket_scope_is_partial_on_a_templated_route_and_exact_at_request_time():
    scope = parse_scope("GET /v1/audio/speech/voices/[a-m]*")
    assert scope.cover(_route("GET", VOICE)) == COVER_PARTIAL
    assert scope.matches(classify_endpoint("GET", "/v1/audio/speech/voices/kai"))
    assert not scope.matches(classify_endpoint("GET", "/v1/audio/speech/voices/zed"))
    assert not scope.is_universal()
    assert not (~scope).is_universal()
    assert not parse_scope("modality:audio/speech").is_subset_of(scope)


# --- every auth knob is a registry setting ---------------------------------


def test_universal_token_is_a_sensitive_setting_readable_from_env_or_file(tmp_path, monkeypatch):
    """`MUSE_TOKEN` goes through the config registry like the other tokens, so
    it can be set in config.yaml and is kept out of worker and job
    environments with the rest of the credentials."""
    assert config.SETTINGS_BY_KEY["auth.token"].env == "MUSE_TOKEN"
    assert {"MUSE_TOKEN", "MUSE_ADMIN_TOKEN", "MUSE_INFERENCE_TOKEN"} <= config.SENSITIVE_ENV

    monkeypatch.setenv("MUSE_TOKEN", "env-root")
    policy = load_policy()
    assert policy.authenticate("Bearer env-root").is_universal()
    assert [t.name for t in policy.tokens] == ["token"]

    monkeypatch.delenv("MUSE_TOKEN")
    assert load_policy().authenticate("Bearer env-root").kind == "invalid"

    (tmp_path / "config.yaml").write_text("auth:\n  token: file-root\n", encoding="utf-8")
    config.reset_config()
    assert load_policy().authenticate("Bearer file-root").is_universal()


def test_tokens_file_setting_locates_the_policy_file(tmp_path, monkeypatch):
    elsewhere = tmp_path / "elsewhere" / "policy.yaml"
    elsewhere.parent.mkdir()
    _write_tokens(elsewhere, [{"name": "far", "secret": "far-secret", "scope": "discovery"}])
    assert load_policy().tokens == ()
    monkeypatch.setenv("MUSE_AUTH_TOKENS_FILE", str(elsewhere))
    assert [t.name for t in load_policy().tokens] == ["far"]


# --- analysing a hostile pattern costs no more than a plain one -------------


def test_pattern_analysis_is_linear_in_the_route_not_the_pattern():
    """One pass over the route per question, whatever the pattern: the state
    set is an integer, so a 256-character pile of wildcards takes the same
    number of steps as `/v1/*`."""
    calls = 0
    real = auth._after_char

    def counting(pattern, states, ch):
        nonlocal calls
        calls += 1
        return real(pattern, states, ch)

    route = "/v1/batches/{batch_id}/steps/{step_id}/output"
    literal_chars = sum(1 for kind, _ch in auth._template_items(route)[0] if kind == auth._LIT)
    hostile = "/" + "*a?" * 84 + "***"
    assert len(hostile) == auth._MAX_ANALYSED_PATTERN
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(auth, "_after_char", counting)
        auth._path_cover.cache_clear()
        # Reachable (the parameters can hold the 84 `a`s) but not every path.
        assert auth._path_cover(hostile, route) == COVER_PARTIAL
        assert 0 < calls <= 2 * literal_chars
        # One that ends in a character the route cannot end in matches nothing.
        assert auth._path_cover("/" + "*a?" * 85, route) == COVER_NONE
    auth._path_cover.cache_clear()


@pytest.mark.parametrize(
    ("pattern", "expected"),
    [
        ("/*", COVER_FULL),
        ("/**", COVER_FULL),
        ("/?*", COVER_FULL),
        ("/*/*", COVER_FULL),
        ("/{a}/*", COVER_FULL),
        ("/{a}/{b}", COVER_FULL),
        ("/{a}/?*", COVER_FULL),
        ("/*/{b}", COVER_FULL),
        ("/?*/?*", COVER_FULL),
        ("/?/{b}", COVER_PARTIAL),
        ("/a*/{b}", COVER_PARTIAL),
        ("/{a}/b", COVER_PARTIAL),
        ("/*a*a*a*", COVER_PARTIAL),
        ("/{a}", COVER_NONE),
        ("/{a}/{b}/{c}", COVER_NONE),
        ("/{a}//{b}", COVER_NONE),
        ("/{a}/", COVER_NONE),          # the trailing slash is trimmed: one segment
        ("{a}/{b}", COVER_FULL),         # a leading slash is added
    ],
)
def test_path_cover_on_a_two_parameter_route(pattern, expected):
    assert auth._path_cover(pattern, "/{x}/{y}") == expected
