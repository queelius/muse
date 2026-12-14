"""Universal token set-algebra engine and unified auth policy for Muse.

Models every Muse HTTP endpoint as an element of a finite universe ``U``
(combining static discovery/telemetry/submit/auth/admin routes with every
modality route discovered via AST from :func:`muse.core.discovery.modality_discovery`).
Every token, anonymous caller, and trusted-LAN peer carries a :class:`ScopeExpr`
representing a Boolean subset of ``U`` built with union (``|``), intersection
(``&``), difference (``-``), and complement (``~`` / ``!``).

Attenuated child tokens (:class:`DerivedTokenStore`) are pure intersections
``parent.scope & requested_scope`` with expiry capped by the parent, making
privilege escalation mathematically impossible.

Import-light by design: stdlib + ``yaml`` + ``muse.core.{config,discovery,securefs}``
only. Never imports ``fastapi``, ``httpx``, ``torch``, or any ML library.
"""
from __future__ import annotations

import datetime
import fnmatch
import functools
import hashlib
import logging
import math
import re
import secrets
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from muse.core import config, securefs
from muse.core.discovery import modality_routes

logger = logging.getLogger("muse.auth")

# --- Constants -------------------------------------------------------------

TOKEN_PREFIX = "muse_"
DERIVED_PREFIX = "muse_d_"

VALID_METHODS: frozenset[str] = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE"})
VALID_GROUPS: frozenset[str] = frozenset({
    "discovery",
    "inference",
    "submit",
    "telemetry",
    "admin",
    "auth",
})

_SHA256_RE = re.compile(r"^(?:sha256:)?([0-9a-fA-F]{64})$", re.IGNORECASE)
_TEMPLATE_SEG_RE = re.compile(r"^\{[^{}/]+\}$")
_TEMPLATE_PART_RE = re.compile(r"(\{[^{}/]+\})")


# --- Endpoint universe U ---------------------------------------------------


def _canonical_path(path: str) -> str:
    """A path with a leading ``/`` and no trailing one. Every other character
    is kept, so two paths a router tells apart stay apart here."""
    raw = path or "/"
    if not raw.startswith("/"):
        raw = "/" + raw
    if len(raw) > 1 and raw.endswith("/"):
        raw = raw.rstrip("/") or "/"
    return raw


def _normalize_pattern(pattern: str) -> str:
    """Normalize a route pattern as written in a scope.

    A ``?`` is kept, because in a pattern it is the one-character wildcard.
    """
    return _canonical_path((pattern or "/").strip())


def _normalize_path(path: str) -> str:
    """Normalize a request target that may still carry its query string
    (a link, a command-line argument): the query is cut off."""
    return _canonical_path((path or "/").split("?", 1)[0])


@dataclass(frozen=True)
class Endpoint:
    """One element of Muse's finite endpoint universe ``U``."""

    method: str
    path: str
    group: str
    modality: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "method", self.method.strip().upper())
        object.__setattr__(self, "path", _canonical_path(self.path))


_STATIC_ENDPOINTS: tuple[Endpoint, ...] = (
    # discovery
    Endpoint("GET", "/", "discovery"),
    Endpoint("GET", "/.well-known/muse.json", "discovery"),
    Endpoint("GET", "/health", "discovery"),
    Endpoint("GET", "/llms.txt", "discovery"),
    Endpoint("GET", "/llms-full.txt", "discovery"),
    Endpoint("GET", "/v1/capabilities", "discovery"),
    Endpoint("GET", "/openapi.json", "discovery"),
    Endpoint("GET", "/v1/models", "discovery"),
    Endpoint("GET", "/dashboard", "discovery"),
    Endpoint("GET", "/favicon.ico", "discovery"),
    # telemetry
    Endpoint("GET", "/status", "telemetry"),
    Endpoint("GET", "/snapshot.sqlite", "telemetry"),
    Endpoint("GET", "/v1/telemetry/report", "telemetry"),
    Endpoint("GET", "/v1/telemetry/series", "telemetry"),
    Endpoint("GET", "/v1/telemetry/profiles", "telemetry"),
    Endpoint("GET", "/v1/telemetry/traces", "telemetry"),
    Endpoint("POST", "/v1/telemetry/logs-ticket", "telemetry"),
    Endpoint("GET", "/v1/telemetry/logs/{model}", "telemetry"),
    # submit
    Endpoint("POST", "/v1/submit", "submit"),
    Endpoint("GET", "/v1/submit", "submit"),
    Endpoint("GET", "/v1/submit/{batch_id}", "submit"),
    Endpoint("GET", "/v1/submit/{batch_id}/steps/{step_id}/output", "submit"),
    Endpoint("DELETE", "/v1/submit/{batch_id}", "submit"),
    # auth
    Endpoint("GET", "/v1/auth/whoami", "auth"),
    Endpoint("POST", "/v1/auth/derive", "auth"),
    Endpoint("GET", "/v1/auth/tokens", "auth"),
    Endpoint("DELETE", "/v1/auth/tokens/{token_id}", "auth"),
    # admin
    Endpoint("POST", "/v1/admin/models/{model_id}/enable", "admin"),
    Endpoint("POST", "/v1/admin/models/{model_id}/disable", "admin"),
    Endpoint("POST", "/v1/admin/models/{model_id}/warmup", "admin"),
    Endpoint("POST", "/v1/admin/models/{model_id}/probe", "admin"),
    Endpoint("POST", "/v1/admin/models/{model_id}/pull", "admin"),
    Endpoint("DELETE", "/v1/admin/models/{model_id}", "admin"),
    Endpoint("POST", "/v1/admin/workers/{port}/restart", "admin"),
    Endpoint("GET", "/v1/admin/jobs", "admin"),
    Endpoint("GET", "/v1/admin/jobs/{job_id}", "admin"),
)


@dataclass(frozen=True)
class _UniverseIndex:
    """``U`` plus the lookup tables :func:`classify_endpoint` needs.

    Built once per discovery scan (see :func:`_universe_index`), so a request
    is classified by a dict lookup and a pass over the templated routes of
    its method rather than by rebuilding and scanning ``U``.
    """

    endpoints: tuple[Endpoint, ...]
    # (method, path) -> the endpoint; keys are unique in U.
    exact: Mapping[tuple[str, str], Endpoint]
    # path -> the first endpoint in U order with that path, whatever its method.
    by_path: Mapping[str, Endpoint]
    # Endpoints whose path has a ``{param}`` segment, in U order.
    templates: tuple[Endpoint, ...]
    # endpoint -> its bit in a coverage mask; ``full_mask`` has every bit set.
    bit: Mapping[Endpoint, int]
    full_mask: int


def _build_universe_index(routes: Iterable[tuple[str, str, str]]) -> _UniverseIndex:
    out: list[Endpoint] = list(_STATIC_ENDPOINTS)
    seen: set[tuple[str, str]] = {(ep.method, ep.path) for ep in out}
    for tag, method, path in routes:
        ep = Endpoint(method=method, path=path, group="inference", modality=tag)
        key = (ep.method, ep.path)
        if key not in seen:
            seen.add(key)
            out.append(ep)

    endpoints = tuple(out)
    by_path: dict[str, Endpoint] = {}
    for ep in endpoints:
        by_path.setdefault(ep.path, ep)
    return _UniverseIndex(
        endpoints=endpoints,
        exact={(ep.method, ep.path): ep for ep in endpoints},
        by_path=by_path,
        templates=tuple(ep for ep in endpoints if "{" in ep.path),
        bit={ep: 1 << i for i, ep in enumerate(endpoints)},
        full_mask=(1 << len(endpoints)) - 1,
    )


_UNIVERSE_CACHE: tuple[tuple[tuple[str, str, str], ...], _UniverseIndex] | None = None


def _universe_index() -> _UniverseIndex:
    """The index for the current discovery scan.

    Memoized on the identity of :func:`muse.core.discovery.modality_routes`'
    result, which is one tuple object for the life of a default scan, so the
    index is rebuilt exactly when discovery is rescanned.
    """
    global _UNIVERSE_CACHE
    routes = modality_routes()
    cached = _UNIVERSE_CACHE
    if cached is not None and cached[0] is routes:
        return cached[1]
    index = _build_universe_index(routes)
    _UNIVERSE_CACHE = (routes, index)
    return index


def endpoint_universe() -> tuple[Endpoint, ...]:
    """The complete, deterministic, finite set ``U`` of Muse endpoints.

    Combines static ``discovery``, ``telemetry``, ``submit``, ``auth``, and
    ``admin`` routes with every ``(method, path)`` discovered dynamically from
    :func:`muse.core.discovery.modality_discovery` (tagged ``group="inference"``
    and ``modality=<tag>``). The same tuple object is returned until discovery
    is rescanned.
    """
    return _universe_index().endpoints


def _is_template_segment(seg: str) -> bool:
    return bool(_TEMPLATE_SEG_RE.match(seg))


def _template_match_score(template_path: str, concrete_path: str) -> int | None:
    """Return count of literal segment matches if ``template_path`` matches ``concrete_path``.

    A ``{param}`` segment in ``template_path`` matches any single non-empty
    segment in ``concrete_path``. Returns ``None`` if they do not match.
    """
    t_segs = template_path.split("/")
    c_segs = concrete_path.split("/")
    if len(t_segs) != len(c_segs):
        return None
    literal_matches = 0
    for t_seg, c_seg in zip(t_segs, c_segs):
        if _is_template_segment(t_seg):
            if not c_seg:
                return None
        elif t_seg == c_seg:
            literal_matches += 1
        else:
            return None
    return literal_matches


def _best_template(
    candidates: Iterable[Endpoint], concrete_path: str,
) -> Endpoint | None:
    """The templated endpoint matching ``concrete_path`` with the most literal
    segments; the earliest in U order wins a tie."""
    best_ep: Endpoint | None = None
    best_score = -1
    for ep in candidates:
        score = _template_match_score(ep.path, concrete_path)
        if score is not None and score > best_score:
            best_score = score
            best_ep = ep
    return best_ep


def classify_endpoint(
    method: str,
    path: str,
    *,
    modality: str | None = None,
    routed: bool = False,
) -> Endpoint:
    """Classify any live HTTP ``(method, path)`` into an :class:`Endpoint`.

    Matches static and template paths across ``discovery``, ``telemetry``,
    ``submit``, ``auth``, ``admin``, and every dynamically discovered modality
    route (so e.g. ``GET /v1/audio/speech/voices/narrator`` resolves to
    ``group="inference", modality="audio/speech"``).

    ``path`` may still carry a query string, which is cut off. Pass
    ``routed=True`` for the path a router matched: its query is already gone,
    so a ``?`` in it is part of the name being asked for, and the endpoint
    must name exactly what the handler will serve.
    """
    norm_method = method.strip().upper()
    norm_path = _canonical_path(path) if routed else _normalize_path(path)
    index = _universe_index()

    # 1. Exact (method, path) match in U.
    # 2. Best template (method, template_path) match in U.
    # 3. Path-only (exact, then template) match in U for alternate HTTP methods.
    found = (
        index.exact.get((norm_method, norm_path))
        or _best_template(
            (ep for ep in index.templates if ep.method == norm_method), norm_path,
        )
        or index.by_path.get(norm_path)
        or _best_template(index.templates, norm_path)
    )
    if found is not None:
        return Endpoint(
            method=norm_method,
            path=norm_path,
            group=found.group,
            modality=modality if modality is not None else found.modality,
        )

    # 4. Prefix fallbacks for unlisted group subpaths.
    for prefix, group in _GROUP_PREFIX_FALLBACKS:
        if norm_path == prefix or norm_path.startswith(prefix + "/"):
            return Endpoint(norm_method, norm_path, group, modality=modality)

    return Endpoint(norm_method, norm_path, "inference", modality=modality)


_GROUP_PREFIX_FALLBACKS: tuple[tuple[str, str], ...] = (
    ("/v1/admin", "admin"),
    ("/v1/auth", "auth"),
    ("/v1/telemetry", "telemetry"),
    ("/v1/submit", "submit"),
    ("/v1/models", "discovery"),
)


# --- Path & glob matching --------------------------------------------------

# How much of one route a scope grants. A route is one element of ``U``; a
# templated route such as ``/v1/audio/speech/voices/{name}`` stands for every
# request path that fills in its ``{param}`` segments, and a scope can grant
# all of them, none of them, or only some (``.../voices/narrator``). The three
# values form Kleene's strong three-valued logic under ``min`` / ``max`` /
# ``2 - x``, which is how compound scopes combine them.
COVER_NONE, COVER_PARTIAL, COVER_FULL = 0, 1, 2


def _glob_chunk_to_regex(chunk: str) -> str:
    """Translate a literal+glob fragment to regex without anchors."""
    i = 0
    n = len(chunk)
    parts: list[str] = []
    while i < n:
        c = chunk[i]
        if c == "*":
            parts.append(".*")
            i += 1
        elif c == "?":
            parts.append(".")
            i += 1
        elif c == "[":
            j = i + 1
            if j < n and chunk[j] in ("!", "^"):
                j += 1
            if j < n and chunk[j] == "]":
                j += 1
            while j < n and chunk[j] != "]":
                j += 1
            if j >= n:
                parts.append(r"\[")
                i += 1
            else:
                inner = chunk[i + 1 : j]
                if inner.startswith("!"):
                    inner = "^" + inner[1:]
                parts.append(f"[{inner}]")
                i = j + 1
        else:
            parts.append(re.escape(c))
            i += 1
    return "".join(parts)


@functools.lru_cache(maxsize=4096)
def _compiled_pattern(pat: str) -> re.Pattern[str]:
    """The anchored regex for one normalized route pattern (use ``.match``).

    A pattern without ``{`` is an ``fnmatch`` glob. One with ``{param}``
    pieces matches each as a single non-empty path segment and the rest as a
    glob. Both let ``*`` and ``?`` cross ``/``. A pattern whose bracket class
    is not a valid regex class matches only itself.
    """
    try:
        if "{" not in pat:
            return re.compile(fnmatch.translate(pat))
        body = "".join(
            "[^/]+" if _is_template_segment(piece) else _glob_chunk_to_regex(piece)
            for piece in _TEMPLATE_PART_RE.split(pat)
            if piece
        )
        return re.compile(f"(?s:{body})\\Z")
    except re.error:
        return re.compile(f"(?s:{re.escape(pat)})\\Z")


def _path_matches(pattern: str, target: str) -> bool:
    """Whether a route pattern grants one concrete request path.

    Supports exact equality, ``fnmatchcase`` globs (``/v1/audio/*``,
    ``/v1/audio/speech/voices*``), ``{param}`` pieces that match one non-empty
    segment, and mixes of the two (``/v1/submit/{batch_id}/*``).

    ``target`` is always taken literally: braces in a request path are
    ordinary characters, never a template. Questions about a templated route
    as a whole go through :func:`_path_cover`.
    """
    pat = _normalize_pattern(pattern)
    tgt = _canonical_path(target)
    return pat == tgt or _compiled_pattern(pat).match(tgt) is not None


# A bracket-free route pattern is read as a row of items, and a state is "the
# items before position i are matched". A set of states is an int with bit i
# set, so one step over a whole set is a few integer operations whatever the
# pattern's length. A `{param}` piece is two items: one non-slash character,
# then any run of non-slash characters.
_LIT, _SEG = 0, 1  # items of a templated route path: a character; a `{param}`

# Past this length a pattern is not analysed against templated routes; it is
# reported as partial, which is always safe.
_MAX_ANALYSED_PATTERN = 256

# The longest scope expression accepted from a request (``POST
# /v1/auth/derive``). Every route of ``U`` spelled out is about half of it.
MAX_REQUEST_SCOPE_CHARS = 8192


@dataclass(frozen=True)
class _PatternStates:
    """Where each kind of item sits in one route pattern, as bit masks."""

    size: int  # number of items; bit `size` is "the whole pattern matched"
    literal: Mapping[str, int]  # character -> the items that are that character
    one: int  # `?`
    star: int  # `*`
    seg_first: int  # first character of a `{param}`
    seg_rest: int  # the rest of a `{param}`
    skippable: int  # items that may match nothing: `star | seg_rest`
    slash_free: int  # items some non-slash character can pass: all but a literal `/`
    prefix: str  # the literal characters before the first wildcard


def _is_templated(path: str) -> bool:
    return "{" in path and any(_is_template_segment(seg) for seg in path.split("/"))


@functools.lru_cache(maxsize=4096)
def _pattern_states(pat: str) -> _PatternStates:
    """A bracket-free route pattern as masks, mirroring :func:`_compiled_pattern`."""
    literal: dict[str, int] = {}
    one = star = seg_first = seg_rest = 0
    prefix: list[str] = []
    in_prefix = True
    size = 0
    templated = "{" in pat
    for piece in _TEMPLATE_PART_RE.split(pat) if templated else (pat,):
        if not piece:
            continue
        if templated and _is_template_segment(piece):
            seg_first |= 1 << size
            seg_rest |= 1 << (size + 1)
            size += 2
            in_prefix = False
            continue
        for ch in piece:
            if ch == "*":
                star |= 1 << size
                in_prefix = False
            elif ch == "?":
                one |= 1 << size
                in_prefix = False
            else:
                literal[ch] = literal.get(ch, 0) | (1 << size)
                if in_prefix:
                    prefix.append(ch)
            size += 1
    return _PatternStates(
        size=size,
        literal=literal,
        one=one,
        star=star,
        seg_first=seg_first,
        seg_rest=seg_rest,
        skippable=star | seg_rest,
        slash_free=((1 << size) - 1) & ~literal.get("/", 0),
        prefix="".join(prefix),
    )


@functools.lru_cache(maxsize=1024)
def _template_items(route_path: str) -> tuple[tuple[tuple[int, str], ...], str]:
    """A templated route path as items, and its literal prefix. Only whole
    ``{param}`` segments are wildcards, exactly as :func:`classify_endpoint`
    reads them."""
    items: list[tuple[int, str]] = []
    for n, seg in enumerate(route_path.split("/")):
        if n:
            items.append((_LIT, "/"))
        if _is_template_segment(seg):
            items.append((_SEG, ""))
        else:
            items.extend((_LIT, ch) for ch in seg)
    prefix: list[str] = []
    for kind, ch in items:
        if kind != _LIT:
            break
        prefix.append(ch)
    return tuple(items), "".join(prefix)


def _flood(states: int, through: int) -> int:
    """``states`` plus every state reached from one of them by passing only
    items in ``through``. Adding a state to a run of passable items carries
    to the first position after the run, so the run is filled in one sum."""
    return states | ((through + (states & through)) ^ through)


def _after_char(pattern: _PatternStates, states: int, ch: str) -> int:
    """The states after the one character ``ch``."""
    advance = pattern.literal.get(ch, 0) | pattern.one
    stay = pattern.star
    if ch != "/":
        advance |= pattern.seg_first
        stay |= pattern.seg_rest
    return _flood(((states & advance) << 1) | (states & stay), pattern.skippable)


def _after_some_segment(pattern: _PatternStates, states: int) -> int:
    """The states after *some* non-empty slash-free string (exact).

    One such character either moves past an item or stays on a ``*`` or
    inside a ``{param}``; more of them carry on through anything but a
    literal ``/``.
    """
    moved = (states & pattern.slash_free) << 1
    return _flood(moved, pattern.slash_free) | (states & pattern.skippable)


def _after_every_segment(pattern: _PatternStates, states: int) -> int:
    """States the pattern is in after *every* non-empty slash-free string.

    Sound, not complete: only a state that absorbs all of them is kept: on a
    ``*``, in or at the start of a ``{param}``, or at a ``?`` directly
    followed by ``*``.
    """
    kept = states & pattern.skippable
    kept |= (states & pattern.seg_first) << 1
    kept |= (states & pattern.one & (pattern.star >> 1)) << 1
    return _flood(kept, pattern.skippable)


def _reaches_end(
    pattern: _PatternStates,
    template: Sequence[tuple[int, str]],
    after_segment: Callable[[_PatternStates, int], int],
) -> bool:
    """Run the pattern along a templated route, reading each ``{param}`` with
    ``after_segment``: :func:`_after_some_segment` asks whether the pattern
    matches some path of the route, :func:`_after_every_segment` whether it
    matches them all (where ``True`` is a proof and ``False`` is not)."""
    states = _flood(1, pattern.skippable)
    for kind, ch in template:
        if kind == _LIT:
            states = _after_char(pattern, states, ch)
        else:
            states = after_segment(pattern, states)
        if not states:
            return False
    return bool(states >> pattern.size & 1)


@functools.lru_cache(maxsize=16384)
def _path_cover(pattern: str, route_path: str) -> int:
    """How much of one route a route pattern grants (a ``COVER_*`` value).

    For a route without ``{param}`` segments the answer is exact. For a
    templated route, ``COVER_FULL`` and ``COVER_NONE`` are only returned when
    proven for every request path the route stands for; anything else,
    including a pattern with a ``[...]`` class or one too long to analyse, is
    ``COVER_PARTIAL``. The work is linear in the route's length.
    """
    pat = _normalize_pattern(pattern)
    route = _canonical_path(route_path)
    if not _is_templated(route):
        return COVER_FULL if _path_matches(pat, route) else COVER_NONE

    template, route_prefix = _template_items(route)
    analysable = "[" not in pat and len(pat) <= _MAX_ANALYSED_PATTERN
    # Every match of the pattern starts with its literal prefix, and every
    # request to the route starts with the route's: if neither prefix extends
    # the other they share no path.
    if analysable:
        states = _pattern_states(pat)
        pat_prefix = states.prefix
    else:
        specials = [i for i in (pat.find(c) for c in "*?[{") if i >= 0]
        pat_prefix = pat[: min(specials)] if specials else pat
    if not (pat_prefix.startswith(route_prefix) or route_prefix.startswith(pat_prefix)):
        return COVER_NONE
    if not analysable:
        return COVER_PARTIAL
    if _reaches_end(states, template, _after_every_segment):
        return COVER_FULL
    if _reaches_end(states, template, _after_some_segment):
        return COVER_PARTIAL
    return COVER_NONE


# --- Boolean set algebra AST & parser --------------------------------------


class ScopeSyntaxError(ValueError):
    """Raised when a scope expression has invalid syntax, unknown atoms, or cycles."""


# Precedence levels for canonical rendering (higher binds tighter).
_PREC_OR = 0
_PREC_SUB = 1
_PREC_AND = 2
_PREC_NOT = 3
_PREC_ATOM = 4


class _Node:
    """One node of a scope expression, read two ways.

    ``matches`` answers for one concrete request. ``cover`` answers for a
    route of ``U`` as a whole (a ``COVER_*`` value): the two differ only on a
    templated route that a route pattern grants in part.
    """

    prec: int = _PREC_ATOM

    def matches(self, endpoint: Endpoint) -> bool:
        raise NotImplementedError

    def cover(self, endpoint: Endpoint) -> int:
        # Exact for every atom that reads only method, group or modality,
        # which are the same for all requests to one route.
        return COVER_FULL if self.matches(endpoint) else COVER_NONE

    def render(self) -> str:
        raise NotImplementedError


@dataclass(frozen=True)
class _UniversalNode(_Node):
    prec: int = _PREC_ATOM

    def matches(self, endpoint: Endpoint) -> bool:
        return True

    def render(self) -> str:
        return "*"


@dataclass(frozen=True)
class _EmptyNode(_Node):
    prec: int = _PREC_ATOM

    def matches(self, endpoint: Endpoint) -> bool:
        return False

    def render(self) -> str:
        return "none"


@dataclass(frozen=True)
class _GroupNode(_Node):
    group: str
    prec: int = _PREC_ATOM

    def matches(self, endpoint: Endpoint) -> bool:
        return endpoint.group == self.group

    def render(self) -> str:
        return self.group


@dataclass(frozen=True)
class _MethodNode(_Node):
    method: str
    prec: int = _PREC_ATOM

    def matches(self, endpoint: Endpoint) -> bool:
        return endpoint.method == self.method

    def render(self) -> str:
        return self.method


@dataclass(frozen=True)
class _ModalityNode(_Node):
    pattern: str
    prec: int = _PREC_ATOM

    def matches(self, endpoint: Endpoint) -> bool:
        if endpoint.modality is None:
            return False
        return fnmatch.fnmatchcase(endpoint.modality, self.pattern)

    def render(self) -> str:
        return f"modality:{self.pattern}"


@dataclass(frozen=True)
class _RouteNode(_Node):
    method: str | None
    path_pattern: str
    prec: int = _PREC_ATOM

    def matches(self, endpoint: Endpoint) -> bool:
        if self.method is not None and endpoint.method != self.method:
            return False
        return _path_matches(self.path_pattern, endpoint.path)

    def cover(self, endpoint: Endpoint) -> int:
        if self.method is not None and endpoint.method != self.method:
            return COVER_NONE
        return _path_cover(self.path_pattern, endpoint.path)

    def render(self) -> str:
        if self.method is not None:
            return f"{self.method} {self.path_pattern}"
        return self.path_pattern


@dataclass(frozen=True)
class _NotNode(_Node):
    child: _Node
    prec: int = _PREC_NOT

    def matches(self, endpoint: Endpoint) -> bool:
        return not self.child.matches(endpoint)

    def cover(self, endpoint: Endpoint) -> int:
        return COVER_FULL - self.child.cover(endpoint)

    def render(self) -> str:
        inner = self.child.render()
        if self.child.prec < self.prec:
            return f"~({inner})"
        return f"~{inner}"


@dataclass(frozen=True)
class _AndNode(_Node):
    left: _Node
    right: _Node
    prec: int = _PREC_AND

    def matches(self, endpoint: Endpoint) -> bool:
        return self.left.matches(endpoint) and self.right.matches(endpoint)

    def cover(self, endpoint: Endpoint) -> int:
        return min(self.left.cover(endpoint), self.right.cover(endpoint))

    def render(self) -> str:
        lhs = self.left.render()
        rhs = self.right.render()
        if self.left.prec < self.prec:
            lhs = f"({lhs})"
        if self.right.prec < self.prec:
            rhs = f"({rhs})"
        return f"{lhs} & {rhs}"


@dataclass(frozen=True)
class _SubNode(_Node):
    left: _Node
    right: _Node
    prec: int = _PREC_SUB

    def matches(self, endpoint: Endpoint) -> bool:
        return self.left.matches(endpoint) and not self.right.matches(endpoint)

    def cover(self, endpoint: Endpoint) -> int:
        return min(self.left.cover(endpoint), COVER_FULL - self.right.cover(endpoint))

    def render(self) -> str:
        lhs = self.left.render()
        rhs = self.right.render()
        if self.left.prec < self.prec:
            lhs = f"({lhs})"
        if self.right.prec <= self.prec:
            rhs = f"({rhs})"
        return f"{lhs} - {rhs}"


@dataclass(frozen=True)
class _OrNode(_Node):
    left: _Node
    right: _Node
    prec: int = _PREC_OR

    def matches(self, endpoint: Endpoint) -> bool:
        return self.left.matches(endpoint) or self.right.matches(endpoint)

    def cover(self, endpoint: Endpoint) -> int:
        return max(self.left.cover(endpoint), self.right.cover(endpoint))

    def render(self) -> str:
        lhs = self.left.render()
        rhs = self.right.render()
        if self.left.prec < self.prec:
            lhs = f"({lhs})"
        if self.right.prec < self.prec:
            rhs = f"({rhs})"
        return f"{lhs} | {rhs}"


_UNIVERSAL_NODE = _UniversalNode()
_EMPTY_NODE = _EmptyNode()


def _make_not(node: _Node) -> _Node:
    if isinstance(node, _UniversalNode):
        return _EMPTY_NODE
    if isinstance(node, _EmptyNode):
        return _UNIVERSAL_NODE
    return _NotNode(node)


def _make_and(left: _Node, right: _Node) -> _Node:
    if isinstance(left, _EmptyNode) or isinstance(right, _EmptyNode):
        return _EMPTY_NODE
    if isinstance(left, _UniversalNode):
        return right
    if isinstance(right, _UniversalNode):
        return left
    return _AndNode(left, right)


def _make_sub(left: _Node, right: _Node) -> _Node:
    if isinstance(left, _EmptyNode) or isinstance(right, _UniversalNode):
        return _EMPTY_NODE
    if isinstance(right, _EmptyNode):
        return left
    return _SubNode(left, right)


def _make_or(left: _Node, right: _Node) -> _Node:
    if isinstance(left, _UniversalNode) or isinstance(right, _UniversalNode):
        return _UNIVERSAL_NODE
    if isinstance(left, _EmptyNode):
        return right
    if isinstance(right, _EmptyNode):
        return left
    return _OrNode(left, right)


def _granted_wholes(node: _Node) -> Iterator[_Node]:
    """Sub-expressions the scope is contained in by its very shape:
    itself, both sides of an ``&``, and the left side of a ``-``."""
    yield node
    if isinstance(node, _AndNode):
        yield from _granted_wholes(node.left)
        yield from _granted_wholes(node.right)
    elif isinstance(node, _SubNode):
        yield from _granted_wholes(node.left)


@dataclass(frozen=True)
class ScopeExpr:
    """Immutable Boolean set expression over Muse's endpoint universe ``U``.

    A request is decided by :meth:`matches`, which is exact. Questions about
    the scope as a set (:meth:`evaluate`, :meth:`is_empty`,
    :meth:`is_universal`, :meth:`is_subset_of`) are answered route by route
    with :meth:`cover`. Each element of ``U`` is granted in full, not at all,
    or in part (a route pattern naming some of a templated route's paths), and
    the set questions only say yes when that holds for every request the
    routes stand for:

    - ``is_universal`` and ``is_subset_of`` are never wrongly ``True``;
    - ``is_empty`` is never wrongly ``True``;
    - ``evaluate`` never omits a route the scope can reach.

    All four speak of requests to the routes of ``U``; a path outside ``U``
    is decided by :meth:`matches` and belongs to no set.
    """

    raw: str
    _node: _Node

    def matches(self, endpoint: Endpoint) -> bool:
        """Whether the scope grants one concrete request."""
        return self._node.matches(endpoint)

    def cover(self, endpoint: Endpoint) -> int:
        """How much of one route of ``U`` the scope grants (a ``COVER_*`` value)."""
        return self._node.cover(endpoint)

    def overlaps(self, endpoint: Endpoint) -> bool:
        """Whether the scope may grant some request to this route of ``U``."""
        return self._node.cover(endpoint) != COVER_NONE

    @staticmethod
    def _is_live(universe: Iterable[Endpoint] | None) -> bool:
        """Whether ``universe`` is the live ``U`` (omitted, or the very tuple
        :func:`endpoint_universe` returns), whose answers are cached."""
        return universe is None or universe is _universe_index().endpoints

    def _masks(self) -> tuple[_UniverseIndex, int, int]:
        """(index, fully granted routes, reachable routes) for the live ``U``,
        as bit masks, computed once per discovery scan."""
        index = _universe_index()
        cached = self.__dict__.get("_mask_cache")
        if cached is not None and cached[0] is index:
            return cached
        full = reachable = 0
        for ep, bit in index.bit.items():
            cover = self._node.cover(ep)
            if cover == COVER_FULL:
                full |= bit
            if cover != COVER_NONE:
                reachable |= bit
        cached = (index, full, reachable)
        object.__setattr__(self, "_mask_cache", cached)
        return cached

    def evaluate(
        self,
        universe: Iterable[Endpoint] | None = None,
    ) -> frozenset[Endpoint]:
        """The routes the scope can reach, in full or in part."""
        if self._is_live(universe):
            index, _full, reachable = self._masks()
            return frozenset(ep for ep, bit in index.bit.items() if reachable & bit)
        return frozenset(ep for ep in universe if self._node.cover(ep) != COVER_NONE)

    def partial(
        self,
        universe: Iterable[Endpoint] | None = None,
    ) -> frozenset[Endpoint]:
        """The routes the scope reaches only in part."""
        if self._is_live(universe):
            index, full, reachable = self._masks()
            return frozenset(
                ep for ep, bit in index.bit.items() if reachable & ~full & bit
            )
        return frozenset(ep for ep in universe if self._node.cover(ep) == COVER_PARTIAL)

    def is_empty(self, universe: Iterable[Endpoint] | None = None) -> bool:
        if self._is_live(universe):
            return self._masks()[2] == 0
        return all(self._node.cover(ep) == COVER_NONE for ep in universe)

    def is_universal(self, universe: Iterable[Endpoint] | None = None) -> bool:
        if self._is_live(universe):
            index, full, _reachable = self._masks()
            return full == index.full_mask
        return all(self._node.cover(ep) == COVER_FULL for ep in universe)

    def is_subset_of(
        self,
        other: ScopeExpr,
        universe: Iterable[Endpoint] | None = None,
    ) -> bool:
        """Whether every request this scope grants, ``other`` grants too.

        ``True`` is a proof: either ``other`` is part of this scope's own
        shape (``other & x``, ``other - x``), or ``other`` grants in full every
        route this scope can reach. A subset that needs reasoning about which
        paths of a templated route two different patterns share is reported
        ``False``.
        """
        if any(node == other._node for node in _granted_wholes(self._node)):
            return True
        if self._is_live(universe):
            _index, _full, reachable = self._masks()
            return reachable & ~other._masks()[1] == 0
        return all(
            self._node.cover(ep) == COVER_NONE or other._node.cover(ep) == COVER_FULL
            for ep in universe
        )

    def __or__(self, other: ScopeExpr) -> ScopeExpr:
        if not isinstance(other, ScopeExpr):
            return NotImplemented
        node = _make_or(self._node, other._node)
        return ScopeExpr(raw=node.render(), _node=node)

    def __and__(self, other: ScopeExpr) -> ScopeExpr:
        if not isinstance(other, ScopeExpr):
            return NotImplemented
        node = _make_and(self._node, other._node)
        return ScopeExpr(raw=node.render(), _node=node)

    def __sub__(self, other: ScopeExpr) -> ScopeExpr:
        if not isinstance(other, ScopeExpr):
            return NotImplemented
        node = _make_sub(self._node, other._node)
        return ScopeExpr(raw=node.render(), _node=node)

    def __invert__(self) -> ScopeExpr:
        node = _make_not(self._node)
        return ScopeExpr(raw=node.render(), _node=node)

    def __str__(self) -> str:
        return self.raw

    def __repr__(self) -> str:
        return f"ScopeExpr({self.raw!r})"


# --- Lexer & recursive-descent parser --------------------------------------

_OP_STOP_CHARS = frozenset(" \t\r\n()|&~!")
_IDENT_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_"
)


@dataclass(frozen=True)
class _Token:
    kind: str  # LPAREN, RPAREN, PIPE, AMP, MINUS, NOT, STAR, PATH, MODALITY, IDENT, EOF
    value: str
    pos: int


def _tokenize(text: str, named_keys: frozenset[str]) -> list[_Token]:
    tokens: list[_Token] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "(":
            tokens.append(_Token("LPAREN", ch, i))
            i += 1
            continue
        if ch == ")":
            tokens.append(_Token("RPAREN", ch, i))
            i += 1
            continue
        if ch == "|":
            tokens.append(_Token("PIPE", ch, i))
            i += 1
            continue
        if ch == "&":
            tokens.append(_Token("AMP", ch, i))
            i += 1
            continue
        if ch in ("~", "!"):
            tokens.append(_Token("NOT", ch, i))
            i += 1
            continue
        if ch == "-":
            tokens.append(_Token("MINUS", ch, i))
            i += 1
            continue
        if ch == "*":
            # Standalone universal wildcard.
            if i + 1 < n and text[i + 1] not in _OP_STOP_CHARS and text[i + 1] != "-":
                raise ScopeSyntaxError(
                    f"unexpected character {text[i + 1]!r} after '*' at position {i + 1}"
                )
            tokens.append(_Token("STAR", "*", i))
            i += 1
            continue
        if ch == "/":
            start = i
            while i < n and text[i] not in _OP_STOP_CHARS:
                i += 1
            tokens.append(_Token("PATH", text[start:i], start))
            continue
        if text.startswith("modality:", i):
            start = i
            i += len("modality:")
            pat_start = i
            while i < n and text[i] not in _OP_STOP_CHARS:
                i += 1
            pattern = text[pat_start:i]
            if not pattern:
                raise ScopeSyntaxError(
                    f"empty modality pattern at position {start}"
                )
            tokens.append(_Token("MODALITY", pattern, start))
            continue
        if ch in _IDENT_CHARS:
            start = i
            # Check if a hyphenated identifier matches a known named set first.
            if named_keys:
                j = i
                while j < n and (text[j] in _IDENT_CHARS or text[j] == "-"):
                    j += 1
                candidate = text[start:j]
                if "-" in candidate and candidate in named_keys:
                    tokens.append(_Token("IDENT", candidate, start))
                    i = j
                    continue
            while i < n and text[i] in _IDENT_CHARS:
                i += 1
            tokens.append(_Token("IDENT", text[start:i], start))
            continue
        raise ScopeSyntaxError(f"unexpected character {ch!r} at position {i}")

    tokens.append(_Token("EOF", "", n))
    return tokens


class _Parser:
    def __init__(
        self,
        tokens: list[_Token],
        named_sets: Mapping[str, Any],
        resolving: frozenset[str],
    ) -> None:
        self._tokens = tokens
        self._pos = 0
        self._named_sets = named_sets
        self._resolving = resolving

    def _peek(self, offset: int = 0) -> _Token:
        idx = self._pos + offset
        if idx >= len(self._tokens):
            return self._tokens[-1]
        return self._tokens[idx]

    def _advance(self) -> _Token:
        tok = self._peek()
        if self._pos < len(self._tokens) - 1:
            self._pos += 1
        return tok

    def parse(self) -> _Node:
        if self._peek().kind == "EOF":
            raise ScopeSyntaxError("empty scope expression")
        node = self._parse_union()
        if self._peek().kind != "EOF":
            tok = self._peek()
            raise ScopeSyntaxError(
                f"unexpected token {tok.value!r} at position {tok.pos}"
            )
        return node

    def _parse_union(self) -> _Node:
        node = self._parse_diff()
        while self._peek().kind == "PIPE":
            self._advance()
            rhs = self._parse_diff()
            node = _make_or(node, rhs)
        return node

    def _parse_diff(self) -> _Node:
        node = self._parse_inter()
        while self._peek().kind == "MINUS":
            self._advance()
            rhs = self._parse_inter()
            node = _make_sub(node, rhs)
        return node

    def _parse_inter(self) -> _Node:
        node = self._parse_unary()
        while self._peek().kind == "AMP":
            self._advance()
            rhs = self._parse_unary()
            node = _make_and(node, rhs)
        return node

    def _parse_unary(self) -> _Node:
        if self._peek().kind == "NOT":
            self._advance()
            return _make_not(self._parse_unary())
        return self._parse_atom()

    def _parse_atom(self) -> _Node:
        tok = self._peek()
        if tok.kind == "LPAREN":
            self._advance()
            if self._peek().kind == "RPAREN":
                raise ScopeSyntaxError(f"empty parentheses at position {tok.pos}")
            inner = self._parse_union()
            if self._peek().kind != "RPAREN":
                cur = self._peek()
                raise ScopeSyntaxError(
                    f"expected ')' at position {cur.pos}, got {cur.value or 'end of input'!r}"
                )
            self._advance()
            return inner

        if tok.kind == "STAR":
            self._advance()
            return _UNIVERSAL_NODE

        if tok.kind == "PATH":
            self._advance()
            return _RouteNode(method=None, path_pattern=_normalize_pattern(tok.value))

        if tok.kind == "MODALITY":
            self._advance()
            return _ModalityNode(pattern=tok.value)

        if tok.kind == "IDENT":
            self._advance()
            val = tok.value

            # Method-prefixed route pattern: e.g. `POST /v1/audio/speech`
            if val.upper() in VALID_METHODS and self._peek().kind == "PATH":
                path_tok = self._advance()
                return _RouteNode(
                    method=val.upper(),
                    path_pattern=_normalize_pattern(path_tok.value),
                )

            if val == "all":
                return _UNIVERSAL_NODE
            if val in ("none", "empty"):
                return _EMPTY_NODE
            if val in VALID_GROUPS:
                return _GroupNode(group=val)
            if val in VALID_METHODS:
                return _MethodNode(method=val)

            if val in self._named_sets:
                if val in self._resolving:
                    raise ScopeSyntaxError(f"cyclic scope reference: {val!r}")
                target = self._named_sets[val]
                if isinstance(target, ScopeExpr):
                    return target._node
                expanded = _parse_scope_node(
                    target,
                    named_sets=self._named_sets,
                    resolving=self._resolving | {val},
                )
                return expanded

            raise ScopeSyntaxError(
                f"unknown scope atom {val!r} at position {tok.pos}"
            )

        raise ScopeSyntaxError(
            f"unexpected token {tok.value or 'end of input'!r} at position {tok.pos}"
        )


def _parse_scope_node(
    spec: str | Sequence[str] | ScopeExpr,
    *,
    named_sets: Mapping[str, Any] | None = None,
    resolving: frozenset[str] = frozenset(),
) -> _Node:
    if isinstance(spec, ScopeExpr):
        return spec._node

    sets = named_sets or {}
    named_keys = frozenset(sets.keys())

    if isinstance(spec, str):
        if not spec.strip():
            raise ScopeSyntaxError("empty scope expression")
        tokens = _tokenize(spec, named_keys)
        return _Parser(tokens, sets, resolving).parse()

    if isinstance(spec, (list, tuple)):
        if len(spec) == 0:
            return _EMPTY_NODE
        positives: list[_Node] = []
        negatives: list[_Node] = []
        for idx, item in enumerate(spec):
            if not isinstance(item, str):
                raise ScopeSyntaxError(
                    f"scope list element {idx} must be a string, got {type(item).__name__}"
                )
            stripped = item.strip()
            if not stripped:
                raise ScopeSyntaxError(f"empty scope item at index {idx}")
            if stripped[0] in ("-", "!"):
                rest = stripped[1:].strip()
                if not rest:
                    raise ScopeSyntaxError(
                        f"missing scope expression after {stripped[0]!r} at index {idx}"
                    )
                negatives.append(
                    _parse_scope_node(rest, named_sets=sets, resolving=resolving)
                )
            else:
                positives.append(
                    _parse_scope_node(stripped, named_sets=sets, resolving=resolving)
                )

        acc: _Node = _EMPTY_NODE
        for p in positives:
            acc = _make_or(acc, p)
        for neg in negatives:
            acc = _make_sub(acc, neg)
        return acc

    raise ScopeSyntaxError(
        f"scope must be a string or list of strings, got {type(spec).__name__}"
    )


def parse_scope(
    spec: str | Sequence[str] | ScopeExpr,
    *,
    named_sets: Mapping[str, str | Sequence[str] | ScopeExpr] | None = None,
) -> ScopeExpr:
    """Parse a scope string or list shorthand into a :class:`ScopeExpr`.

    Raises :class:`ScopeSyntaxError` on invalid syntax, unknown atoms, or
    cyclic named-set references.
    """
    node = _parse_scope_node(spec, named_sets=named_sets)
    return ScopeExpr(raw=node.render(), _node=node)


UNIVERSAL: ScopeExpr = parse_scope("*")
EMPTY: ScopeExpr = parse_scope("none")


# --- Token hashing, verification & identity --------------------------------


def hash_token(raw_token: str) -> str:
    """Return ``"sha256:<hex>"`` for ``raw_token`` (UTF-8 encoded)."""
    digest = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


def generate_token(*, derived: bool = False) -> str:
    """Generate a high-entropy Muse bearer token."""
    prefix = DERIVED_PREFIX if derived else TOKEN_PREFIX
    return prefix + secrets.token_urlsafe(32)


def _normalize_sha256(value: str) -> str | None:
    match = _SHA256_RE.match(value.strip())
    if not match:
        return None
    return "sha256:" + match.group(1).lower()


def verify_secret(
    presented: str,
    *,
    secret: str | None = None,
    secret_sha256: str | None = None,
) -> bool:
    """Constant-time verification of ``presented`` against ``secret`` or ``secret_sha256``.

    Always hashes to fixed-size UTF-8 SHA-256 digests before calling
    :func:`secrets.compare_digest` so response timing does not leak length or
    prefix bytes and non-ASCII credentials never raise ``TypeError``.
    """
    if not isinstance(presented, str) or not presented:
        return False

    presented_digest = hash_token(presented).encode("utf-8")

    if secret_sha256 is not None:
        normalized = _normalize_sha256(secret_sha256)
        if normalized is None:
            return False
        return secrets.compare_digest(presented_digest, normalized.encode("utf-8"))

    if secret is not None:
        if not secret:
            return False
        expected_digest = hash_token(secret).encode("utf-8")
        return secrets.compare_digest(presented_digest, expected_digest)

    return False


def _presented_digest(presented: str | None) -> bytes | None:
    """The digest of a presented credential, hashed once per request and then
    compared against every stored digest with :func:`_digest_matches`."""
    if not isinstance(presented, str) or not presented:
        return None
    return hash_token(presented).encode("utf-8")


def _stored_digest(secret_sha256: str) -> bytes | None:
    """A stored ``sha256:<hex>`` digest in the form credentials are compared
    in, or ``None`` if it is not a digest (which then matches nothing)."""
    normalized = _normalize_sha256(secret_sha256)
    return normalized.encode("utf-8") if normalized is not None else None


def bearer_credential(authorization: str | None) -> str | None:
    """Extract the credential from an ``Authorization: Bearer <token>`` header.

    Scheme matching is case-insensitive (RFC 7235); the credential itself is
    returned verbatim (not stripped). Returns ``None`` if absent or non-Bearer.
    """
    if not authorization:
        return None
    scheme, sep, credential = authorization.partition(" ")
    if not sep or scheme.lower() != "bearer":
        return None
    return credential


def _stable_token_id(secret_sha256: str) -> str:
    """Derive a short, non-secret, deterministic ``tok_<12hex>`` identifier."""
    digest = hashlib.sha256(
        f"muse-token-id:{secret_sha256}".encode("utf-8")
    ).hexdigest()
    return f"tok_{digest[:12]}"


# --- Principals, TokenSpec & DerivedTokenStore -----------------------------


@dataclass(frozen=True)
class TokenSpec:
    """In-memory token descriptor. Always stores ``secret_sha256``, never raw secret."""

    token_id: str
    name: str
    scope: ScopeExpr
    secret_sha256: str
    source: str  # "env" | "config" | "file" | "derived"
    parent_id: str | None = None
    created_at: float | None = None
    expires_at: float | None = None

    def is_expired(self, *, now: float | None = None) -> bool:
        if self.expires_at is None:
            return False
        current = time.time() if now is None else float(now)
        return current >= self.expires_at


@dataclass(frozen=True)
class Principal:
    """Authenticated (or anonymous / trusted / invalid) caller identity."""

    id: str
    name: str
    kind: str  # "anonymous" | "trusted" | "token" | "derived" | "invalid"
    scope: ScopeExpr
    parent_id: str | None = None
    expires_at: float | None = None

    def allows(self, endpoint: Endpoint) -> bool:
        """Whether this caller may make one concrete request."""
        return self.scope.matches(endpoint)

    def may_use(self, route: Endpoint) -> bool:
        """Whether this caller may make some request to a route of ``U``.

        The question to ask when deciding what to advertise: a caller scoped
        to ``.../voices/narrator`` may use ``.../voices/{name}``, though not
        every path under it.
        """
        return self.scope.overlaps(route)

    def is_universal(self, universe: Iterable[Endpoint] | None = None) -> bool:
        return self.scope.is_universal(universe)


class DerivedTokenStore:
    """Thread-safe in-memory store for attenuated runtime-derived child tokens."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._tokens: dict[str, TokenSpec] = {}

    def _prune_unlocked(self, now: float) -> None:
        expired = [
            tid for tid, spec in self._tokens.items()
            if spec.expires_at is not None and now >= spec.expires_at
        ]
        for tid in expired:
            del self._tokens[tid]

    def derive(
        self,
        parent: Principal,
        requested_scope: ScopeExpr,
        *,
        name: str | None = None,
        ttl_seconds: float = 3600.0,
        max_ttl_seconds: float = 86400.0,
        universe: Iterable[Endpoint] | None = None,
        now: float | None = None,
    ) -> tuple[str, TokenSpec]:
        """Mint a child token with ``effective_scope = parent.scope & requested_scope``.

        - Mathematically cannot escalate beyond ``parent.scope``.
        - Rejects empty resulting scope with ``ValueError("derived scope is empty")``.
        - Caps ``expires_at`` by both ``max_ttl_seconds`` and ``parent.expires_at``.
        - Returns ``(raw_token, spec)``; the raw token is never stored.
        """
        if parent.kind == "invalid":
            raise ValueError("cannot derive from an invalid principal")
        if not math.isfinite(ttl_seconds) or ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive and finite")
        if not math.isfinite(max_ttl_seconds) or max_ttl_seconds <= 0:
            raise ValueError("max_ttl_seconds must be positive and finite")

        current = time.time() if now is None else float(now)
        if parent.expires_at is not None and current >= parent.expires_at:
            raise ValueError("parent token is expired")

        effective_scope = parent.scope & requested_scope
        if effective_scope.is_empty(universe):
            raise ValueError("derived scope is empty")

        capped_ttl = min(float(ttl_seconds), float(max_ttl_seconds))
        expires_at = current + capped_ttl
        if parent.expires_at is not None:
            expires_at = min(expires_at, parent.expires_at)

        raw_token = generate_token(derived=True)
        digest = hash_token(raw_token)
        token_id = f"tok_{secrets.token_hex(6)}"
        token_name = name.strip() if name and name.strip() else f"{parent.name}/{token_id}"

        spec = TokenSpec(
            token_id=token_id,
            name=token_name,
            scope=effective_scope,
            secret_sha256=digest,
            source="derived",
            parent_id=parent.id,
            created_at=current,
            expires_at=expires_at,
        )
        with self._lock:
            self._prune_unlocked(current)
            self._tokens[token_id] = spec
        return raw_token, spec

    def match(
        self,
        presented: str,
        *,
        now: float | None = None,
    ) -> TokenSpec | None:
        """Constant-time scan over active non-expired derived tokens.

        The presented credential is hashed once; every live token's digest is
        then compared with no early exit.
        """
        current = time.time() if now is None else float(now)
        with self._lock:
            self._prune_unlocked(current)
            snapshot = tuple(self._tokens.values())

        digest = _presented_digest(presented)
        if digest is None:
            return None
        matched: TokenSpec | None = None
        for spec in snapshot:
            # Derived digests are written by `derive` and already normalized.
            if secrets.compare_digest(digest, spec.secret_sha256.encode("utf-8")):
                matched = spec
        return matched

    def revoke(self, token_id: str) -> list[str]:
        """Revoke ``token_id`` and recursively revoke every descendant."""
        with self._lock:
            revoked: list[str] = []
            seen: set[str] = set()
            queue: list[str] = [token_id]

            if token_id in self._tokens:
                revoked.append(token_id)
                seen.add(token_id)

            while queue:
                current_id = queue.pop(0)
                for tid, spec in list(self._tokens.items()):
                    if spec.parent_id == current_id and tid not in seen:
                        seen.add(tid)
                        revoked.append(tid)
                        queue.append(tid)

            for tid in revoked:
                self._tokens.pop(tid, None)
            return revoked

    def list_active(
        self,
        *,
        owner_id: str | None = None,
        include_all: bool = False,
        now: float | None = None,
    ) -> list[TokenSpec]:
        """List active non-expired derived tokens, optionally filtered to ``owner_id``'s tree."""
        current = time.time() if now is None else float(now)
        with self._lock:
            self._prune_unlocked(current)
            snapshot = list(self._tokens.values())

        if include_all or owner_id is None:
            return snapshot

        # Collect owner_id itself (if present) and all transitive descendants.
        by_parent: dict[str | None, list[TokenSpec]] = {}
        by_id: dict[str, TokenSpec] = {}
        for spec in snapshot:
            by_id[spec.token_id] = spec
            by_parent.setdefault(spec.parent_id, []).append(spec)

        owned_ids: set[str] = set()
        queue: list[str] = [owner_id]
        if owner_id in by_id:
            owned_ids.add(owner_id)
        while queue:
            cur = queue.pop(0)
            for child in by_parent.get(cur, ()):
                if child.token_id not in owned_ids:
                    owned_ids.add(child.token_id)
                    queue.append(child.token_id)

        return [spec for spec in snapshot if spec.token_id in owned_ids]

    def clear(self) -> None:
        with self._lock:
            self._tokens.clear()


# --- AuthPolicy & AuthDecision ---------------------------------------------


@dataclass(frozen=True)
class AuthDecision:
    """Result of authorizing a request against an :class:`AuthPolicy`."""

    allowed: bool
    principal: Principal
    status: int  # 200 | 401 | 403 | 503
    code: str | None
    message: str | None


class AuthPolicy:
    """Unified authorization policy over Muse's endpoint universe."""

    def __init__(
        self,
        *,
        anonymous_scope: ScopeExpr,
        trusted_scope: ScopeExpr,
        tokens: Sequence[TokenSpec] = (),
        named_sets: Mapping[str, ScopeExpr] | None = None,
        derived_store: DerivedTokenStore | None = None,
    ) -> None:
        self.anonymous_scope = anonymous_scope
        self.trusted_scope = trusted_scope
        self.tokens: tuple[TokenSpec, ...] = tuple(tokens)
        self.named_sets: dict[str, ScopeExpr] = dict(named_sets or {})
        self.derived_store: DerivedTokenStore = (
            derived_store if derived_store is not None else get_derived_store()
        )
        # Each static token beside its digest as compared, normalized once
        # here rather than on every request.
        self._static_digests: tuple[tuple[bytes, TokenSpec], ...] = tuple(
            (stored, spec)
            for spec in self.tokens
            if (stored := _stored_digest(spec.secret_sha256)) is not None
        )

    def authenticate(
        self,
        authorization: str | None,
        *,
        trusted_lan: bool = False,
        now: float | None = None,
    ) -> Principal:
        """Resolve an HTTP ``Authorization`` header + LAN trust flag to a :class:`Principal`.

        If a Bearer credential is supplied, it is always checked against static
        and derived tokens (even on a trusted LAN, so localhost callers can test
        and use scoped tokens). An invalid or expired Bearer credential resolves
        to ``Principal(kind="invalid", scope=EMPTY)``.
        """
        current = time.time() if now is None else float(now)
        presented = bearer_credential(authorization)

        if presented is not None:
            matched_static: TokenSpec | None = None
            # Hash the credential once, then compare it in constant time with
            # every static token (no early exit; the last unexpired match wins).
            digest = _presented_digest(presented)
            for stored, spec in self._static_digests if digest is not None else ():
                if secrets.compare_digest(digest, stored):
                    if not spec.is_expired(now=current):
                        matched_static = spec
            matched_derived = self.derived_store.match(presented, now=current)

            if matched_static is not None:
                return Principal(
                    id=matched_static.token_id,
                    name=matched_static.name,
                    kind="token",
                    scope=matched_static.scope,
                    parent_id=matched_static.parent_id,
                    expires_at=matched_static.expires_at,
                )
            if matched_derived is not None:
                return Principal(
                    id=matched_derived.token_id,
                    name=matched_derived.name,
                    kind="derived",
                    scope=matched_derived.scope,
                    parent_id=matched_derived.parent_id,
                    expires_at=matched_derived.expires_at,
                )
            return Principal(
                id="invalid",
                name="invalid",
                kind="invalid",
                scope=EMPTY,
            )

        if trusted_lan:
            return Principal(
                id="trusted-lan",
                name="trusted-lan",
                kind="trusted",
                scope=self.trusted_scope,
            )

        return Principal(
            id="anonymous",
            name="anonymous",
            kind="anonymous",
            scope=self.anonymous_scope,
        )

    def any_token_allows(
        self,
        endpoint: Endpoint,
        *,
        now: float | None = None,
    ) -> bool:
        """Return ``True`` if at least one active static or derived token grants ``endpoint``."""
        current = time.time() if now is None else float(now)
        for spec in self.tokens:
            if not spec.is_expired(now=current) and spec.scope.matches(endpoint):
                return True
        for spec in self.derived_store.list_active(include_all=True, now=current):
            if spec.scope.matches(endpoint):
                return True
        return False

    def authorize(
        self,
        endpoint: Endpoint,
        authorization: str | None,
        *,
        trusted_lan: bool = False,
        now: float | None = None,
    ) -> AuthDecision:
        """Evaluate access for ``endpoint`` and return an :class:`AuthDecision`."""
        principal = self.authenticate(
            authorization,
            trusted_lan=trusted_lan,
            now=now,
        )
        if principal.allows(endpoint):
            return AuthDecision(
                allowed=True,
                principal=principal,
                status=200,
                code=None,
                message=None,
            )
        # Authenticated caller (valid static/derived token or trusted LAN with
        # a restricted scope) whose set S(principal) excludes this endpoint.
        if principal.kind in ("token", "derived", "trusted"):
            return AuthDecision(
                allowed=False,
                principal=principal,
                status=403,
                code="insufficient_scope",
                message=(
                    f"Token {principal.name!r} does not grant access to "
                    f"{endpoint.method} {endpoint.path}"
                ),
            )
        # Closed-by-default: when neither anonymous, trusted LAN, nor any
        # configured/derived token can unlock this endpoint, surface 503 even
        # if an unauthenticated caller sent an unrecognized Bearer header.
        if (
            not self.anonymous_scope.matches(endpoint)
            and not (trusted_lan and self.trusted_scope.matches(endpoint))
            and not self.any_token_allows(endpoint, now=now)
        ):
            if endpoint.group == "admin":
                return AuthDecision(
                    allowed=False,
                    principal=principal,
                    status=503,
                    code="admin_disabled",
                    message=(
                        "Admin endpoints require an admin token "
                        "(MUSE_ADMIN_TOKEN, admin.token, or tokens.yaml)"
                    ),
                )
            if endpoint.group == "telemetry":
                return AuthDecision(
                    allowed=False,
                    principal=principal,
                    status=503,
                    code="dashboard_closed",
                    message=(
                        "Telemetry endpoints require a token "
                        "(MUSE_ADMIN_TOKEN, admin.token, or tokens.yaml)"
                    ),
                )
            return AuthDecision(
                allowed=False,
                principal=principal,
                status=503,
                code="endpoint_disabled",
                message=(
                    f"No configured token grants access to "
                    f"{endpoint.method} {endpoint.path}"
                ),
            )
        if principal.kind == "invalid":
            return AuthDecision(
                allowed=False,
                principal=principal,
                status=403,
                code="invalid_token",
                message="Invalid bearer token",
            )
        if principal.kind == "anonymous":
            return AuthDecision(
                allowed=False,
                principal=principal,
                status=401,
                code="missing_token",
                message="Authorization: Bearer <token> required",
            )

        return AuthDecision(
            allowed=False,
            principal=principal,
            status=403,
            code="insufficient_scope",
            message=(
                f"Token {principal.name!r} does not grant access to "
                f"{endpoint.method} {endpoint.path}"
            ),
        )


# --- Policy loading & tokens.yaml persistence ------------------------------

_DEFAULT_DERIVED_STORE = DerivedTokenStore()
_TOKENS_FILE_CACHE_LOCK = threading.RLock()
_TOKENS_FILE_CACHE: dict[str, tuple[tuple | None, dict[str, Any]]] = {}
# The last policy built and everything it was built from: (inputs, policy).
_POLICY_CACHE: tuple[tuple, AuthPolicy] | None = None


def get_derived_store() -> DerivedTokenStore:
    """Return the process-wide default :class:`DerivedTokenStore`."""
    return _DEFAULT_DERIVED_STORE


def reset_policy_cache() -> None:
    """Clear the ``tokens.yaml`` identity cache and the built policy (test seam)."""
    global _POLICY_CACHE
    with _TOKENS_FILE_CACHE_LOCK:
        _TOKENS_FILE_CACHE.clear()
        _POLICY_CACHE = None


def _resolve_tokens_file_path() -> Path:
    raw = config.get("auth.tokens_file")
    if raw and str(raw).strip():
        return Path(str(raw).strip()).expanduser()
    catalog_dir = Path(config.get("paths.catalog_dir")).expanduser()
    return catalog_dir / "tokens.yaml"


def _load_tokens_yaml_cached(path: Path) -> dict[str, Any]:
    key = str(path)
    try:
        info = path.stat()
    except FileNotFoundError:
        with _TOKENS_FILE_CACHE_LOCK:
            _TOKENS_FILE_CACHE.pop(key, None)
        return {}

    ident = securefs.file_identity(path, info)
    with _TOKENS_FILE_CACHE_LOCK:
        cached = _TOKENS_FILE_CACHE.get(key)
        if cached is not None and cached[0] == ident:
            return cached[1]

    text = path.read_text(encoding="utf-8")
    loaded = yaml.safe_load(text)
    if loaded is None:
        data: dict[str, Any] = {}
    elif isinstance(loaded, dict):
        data = loaded
    else:
        raise ScopeSyntaxError(f"tokens file {path} must be a YAML mapping")

    with _TOKENS_FILE_CACHE_LOCK:
        _TOKENS_FILE_CACHE[key] = (ident, data)
    return data


def _parse_timestamp(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"invalid timestamp: {value!r}")
    if isinstance(value, (int, float)):
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError(f"non-finite timestamp: {value!r}")
        return fval
    if isinstance(value, datetime.datetime):
        dt = value
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        return dt.timestamp()
    if isinstance(value, datetime.date):
        dt = datetime.datetime(
            value.year, value.month, value.day, tzinfo=datetime.timezone.utc
        )
        return dt.timestamp()
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        if raw.endswith(("Z", "z")):
            raw = raw[:-1] + "+00:00"
        dt = datetime.datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        return dt.timestamp()
    raise ValueError(f"unsupported timestamp type: {type(value).__name__}")


def _config_source_label(key: str) -> str:
    src = config.source(key)
    return "env" if src == "env" else "config"


def _tokens_file_identity(path: Path) -> tuple | None:
    try:
        return securefs.file_identity(path, path.stat())
    except FileNotFoundError:
        return None


def load_policy(*, derived_store: DerivedTokenStore | None = None) -> AuthPolicy:
    """The active :class:`AuthPolicy` from env, config, and ``tokens.yaml``.

    Called on every request, so the built policy is reused until one of its
    inputs changes: the tokens file's identity (an edit or atomic replace
    takes effect on the next request), the three token settings, or
    ``telemetry.require_auth``. Token settings are compared by digest. A
    policy that fails to build is never cached, so the error repeats until
    the file is fixed.
    """
    global _POLICY_CACHE
    tokens_path = _resolve_tokens_file_path()
    muse_token = (config.get("auth.token") or "").strip()
    admin_token = (config.get("admin.token") or "").strip()
    inference_token = (config.get("server.inference_token") or "").strip()
    store = derived_store if derived_store is not None else get_derived_store()
    inputs = (
        str(tokens_path),
        _tokens_file_identity(tokens_path),
        hash_token(muse_token) if muse_token else None,
        hash_token(admin_token) if admin_token else None,
        hash_token(inference_token) if inference_token else None,
        bool(config.get("telemetry.require_auth")),
        id(store),
    )
    cached = _POLICY_CACHE
    if cached is not None and cached[0] == inputs:
        return cached[1]
    policy = _build_policy(
        tokens_path,
        muse_token=muse_token,
        admin_token=admin_token,
        inference_token=inference_token,
        derived_store=store,
    )
    _POLICY_CACHE = (inputs, policy)
    return policy


def _build_policy(
    tokens_path: Path,
    *,
    muse_token: str,
    admin_token: str,
    inference_token: str,
    derived_store: DerivedTokenStore,
) -> AuthPolicy:
    file_data = _load_tokens_yaml_cached(tokens_path)

    raw_sets: dict[str, Any] = {}
    if "sets" in file_data and file_data["sets"] is not None:
        if not isinstance(file_data["sets"], dict):
            raise ScopeSyntaxError(f"'sets' in {tokens_path} must be a mapping")
        raw_sets = dict(file_data["sets"])

    named_sets: dict[str, ScopeExpr] = {
        name: parse_scope(expr, named_sets=raw_sets)
        for name, expr in raw_sets.items()
    }

    tokens: list[TokenSpec] = []

    # 1. MUSE_TOKEN (env, optional universal * token)
    if muse_token:
        digest = hash_token(muse_token)
        tokens.append(
            TokenSpec(
                token_id=_stable_token_id(digest),
                name="token",
                scope=UNIVERSAL,
                secret_sha256=digest,
                source="env",
            )
        )

    # 2. admin.token / MUSE_ADMIN_TOKEN -> universal * token
    if admin_token:
        digest = hash_token(admin_token)
        tokens.append(
            TokenSpec(
                token_id=_stable_token_id(digest),
                name="admin",
                scope=UNIVERSAL,
                secret_sha256=digest,
                source=_config_source_label("admin.token"),
            )
        )

    # 3. server.inference_token / MUSE_INFERENCE_TOKEN -> inference | submit
    if inference_token:
        digest = hash_token(inference_token)
        tokens.append(
            TokenSpec(
                token_id=_stable_token_id(digest),
                name="inference",
                scope=parse_scope("inference | submit"),
                secret_sha256=digest,
                source=_config_source_label("server.inference_token"),
            )
        )

    # 4. tokens.yaml entries
    raw_tokens = file_data.get("tokens")
    if raw_tokens is not None:
        if not isinstance(raw_tokens, list):
            raise ScopeSyntaxError(f"'tokens' in {tokens_path} must be a list")
        for idx, entry in enumerate(raw_tokens):
            if not isinstance(entry, dict):
                raise ScopeSyntaxError(
                    f"tokens[{idx}] in {tokens_path} must be a mapping"
                )
            raw_sha = entry.get("sha256") or entry.get("secret_sha256")
            raw_secret = entry.get("secret")
            if raw_sha is not None:
                digest = _normalize_sha256(str(raw_sha))
                if digest is None:
                    raise ScopeSyntaxError(
                        f"tokens[{idx}] in {tokens_path} has invalid sha256 digest"
                    )
            elif raw_secret is not None:
                secret_str = str(raw_secret).strip()
                if not secret_str:
                    raise ScopeSyntaxError(
                        f"tokens[{idx}] in {tokens_path} has empty secret"
                    )
                digest = hash_token(secret_str)
            else:
                raise ScopeSyntaxError(
                    f"tokens[{idx}] in {tokens_path} requires 'sha256' or 'secret'"
                )

            if "scope" not in entry or entry["scope"] is None:
                raise ScopeSyntaxError(
                    f"tokens[{idx}] in {tokens_path} missing required 'scope'"
                )
            scope = parse_scope(entry["scope"], named_sets=raw_sets)
            token_name = str(entry.get("name") or entry.get("id") or f"token-{idx}").strip()
            token_id = str(entry["id"]).strip() if entry.get("id") else _stable_token_id(digest)
            expires_at = _parse_timestamp(entry.get("expires_at"))
            created_at = _parse_timestamp(entry.get("created_at"))
            tokens.append(
                TokenSpec(
                    token_id=token_id,
                    name=token_name,
                    scope=scope,
                    secret_sha256=digest,
                    source="file",
                    created_at=created_at,
                    expires_at=expires_at,
                )
            )

    # 5. anonymous_scope
    if "anonymous" in file_data and file_data["anonymous"] is not None:
        anonymous_scope = parse_scope(file_data["anonymous"], named_sets=raw_sets)
    else:
        anonymous_scope = parse_scope("discovery")
        if not inference_token:
            anonymous_scope = anonymous_scope | parse_scope("inference | submit")
        if not config.get("telemetry.require_auth"):
            anonymous_scope = anonymous_scope | parse_scope("telemetry")

    # 6. trusted_scope
    if "trusted" in file_data and file_data["trusted"] is not None:
        trusted_scope = parse_scope(file_data["trusted"], named_sets=raw_sets)
    else:
        trusted_scope = UNIVERSAL

    return AuthPolicy(
        anonymous_scope=anonymous_scope,
        trusted_scope=trusted_scope,
        tokens=tokens,
        named_sets=named_sets,
        derived_store=derived_store,
    )


def write_token_entry(
    tokens_path: Path,
    *,
    name: str,
    scope: str,
    secret_sha256: str,
) -> Path:
    """Atomically add or update a token entry in ``tokens_path`` with mode ``0o600``."""
    target = Path(tokens_path).expanduser()
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("token name must be non-empty")

    normalized_digest = _normalize_sha256(secret_sha256)
    if normalized_digest is None:
        raise ValueError("secret_sha256 must be a valid sha256:<64-hex> digest")

    target.parent.mkdir(mode=securefs.PRIVATE_DIR_MODE, parents=True, exist_ok=True)

    existing: dict[str, Any] = {}
    if target.exists():
        loaded = yaml.safe_load(target.read_text(encoding="utf-8"))
        if loaded is not None:
            if not isinstance(loaded, dict):
                raise ScopeSyntaxError(f"tokens file {target} must be a YAML mapping")
            existing = dict(loaded)

    raw_sets = existing.get("sets") if isinstance(existing.get("sets"), dict) else {}
    # Validate scope expression against any sets defined in the file.
    parse_scope(scope, named_sets=raw_sets)

    entries = list(existing.get("tokens") or [])
    new_entry = {
        "name": clean_name,
        "sha256": normalized_digest,
        "scope": scope,
    }
    updated = False
    for idx, item in enumerate(entries):
        if isinstance(item, dict) and item.get("name") == clean_name:
            merged = dict(item)
            merged.pop("secret", None)
            merged.pop("secret_sha256", None)
            merged["name"] = clean_name
            merged["sha256"] = normalized_digest
            merged["scope"] = scope
            entries[idx] = merged
            updated = True
            break
    if not updated:
        entries.append(new_entry)

    existing["tokens"] = entries
    rendered = yaml.safe_dump(existing, sort_keys=False)
    securefs.atomic_write_text(target, rendered, mode=securefs.PRIVATE_FILE_MODE)

    with _TOKENS_FILE_CACHE_LOCK:
        _TOKENS_FILE_CACHE.pop(str(target), None)

    return target
