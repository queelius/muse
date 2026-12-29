"""Universal token set-algebra engine and unified auth policy for Muse.

Models every Muse HTTP endpoint as an element of a finite universe ``U``
(combining static discovery/telemetry/batches/auth/admin routes with every
modality route discovered via AST from :func:`muse.core.discovery.modality_routes`).
Every token and anonymous caller carries a :class:`ScopeExpr` representing an
exact Boolean subset of ``U`` built with union (``|``), intersection (``&``),
difference (``-``), and complement (``~`` / ``!``).

Because scope atoms name only finite subsets of ``U`` (``*``, ``none``, groups,
HTTP methods, ``modality:<glob>``, and exact route templates from ``U``), every
:class:`ScopeExpr` evaluates to an exact ``frozenset[Endpoint]``.

Durable accounts, minted tokens, and attenuated child tokens live in an
isolated ``0600`` SQLite WAL database (:class:`muse.core.auth_db.AuthDB`).
Derived tokens are pure intersections ``parent.scope & requested_scope`` with
inherited ``account_id`` and expiry capped by the parent, making privilege
escalation mathematically impossible.

Import-light by design: stdlib + ``yaml`` + ``muse.core.{config,discovery,securefs}``
only. Never imports ``fastapi``, ``httpx``, ``torch``, or any ML library.
"""
from __future__ import annotations

import datetime
import fnmatch
import hashlib
import logging
import math
import re
import secrets
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from muse.admin.spec import ADMIN_OPS
from muse.core import config, securefs
from muse.core.discovery import modality_routes

if TYPE_CHECKING:
    from muse.core.auth_db import AuthDB

logger = logging.getLogger("muse.auth")

# --- Constants -------------------------------------------------------------

TOKEN_PREFIX = "muse_"
DERIVED_PREFIX = "muse_d_"

VALID_METHODS: frozenset[str] = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE"})
VALID_GROUPS: frozenset[str] = frozenset({
    "discovery",
    "inference",
    "batches",
    "telemetry",
    "admin",
    "auth",
})

# The longest scope expression accepted from a request (``POST /v1/auth/derive``).
MAX_REQUEST_SCOPE_CHARS = 8192
# Bounds protecting recursive-descent parsing and evaluation from pathological nesting/chains.
MAX_SCOPE_TOKENS = 1024
MAX_SCOPE_DEPTH = 64

_SHA256_RE = re.compile(r"^(?:sha256:)?([0-9a-fA-F]{64})$", re.IGNORECASE)
_TEMPLATE_SEG_RE = re.compile(r"^\{[^{}/]+\}$")
_ROUTE_WILDCARD_CHARS = frozenset("*?[]")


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
    Endpoint("GET", "/v1/capabilities", "discovery"),
    Endpoint("GET", "/openapi.json", "discovery"),
    Endpoint("GET", "/docs", "discovery"),
    Endpoint("GET", "/redoc", "discovery"),
    Endpoint("GET", "/v1/models", "discovery"),
    Endpoint("GET", "/dashboard", "discovery"),
    Endpoint("GET", "/dashboard/{asset}", "discovery"),
    Endpoint("GET", "/dashboard/themes/{theme}", "discovery"),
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
    # batches
    Endpoint("POST", "/v1/batches", "batches"),
    Endpoint("GET", "/v1/batches", "batches"),
    Endpoint("GET", "/v1/batches/{batch_id}", "batches"),
    Endpoint("GET", "/v1/batches/{batch_id}/steps/{step_id}/output", "batches"),
    Endpoint("DELETE", "/v1/batches/{batch_id}", "batches"),
    # auth
    Endpoint("GET", "/v1/auth/whoami", "auth"),
    Endpoint("POST", "/v1/auth/derive", "auth"),
    Endpoint("GET", "/v1/auth/tokens", "auth"),
    Endpoint("DELETE", "/v1/auth/tokens/{token_id}", "auth"),
    # admin: one endpoint per row of the admin operation table
    *(Endpoint(op.method, op.path, op.privilege) for op in ADMIN_OPS),
)


@dataclass(frozen=True)
class _UniverseIndex:
    """``U`` plus the lookup tables :func:`classify_endpoint` needs."""

    endpoints: tuple[Endpoint, ...]
    exact: Mapping[tuple[str, str], Endpoint]
    by_path: Mapping[str, Endpoint]
    templates: tuple[Endpoint, ...]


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
    )


_UNIVERSE_CACHE: tuple[tuple[tuple[str, str, str], ...], _UniverseIndex] | None = None


def _universe_index() -> _UniverseIndex:
    """The index for the current discovery scan, memoized on ``modality_routes()``."""
    global _UNIVERSE_CACHE
    routes = modality_routes()
    cached = _UNIVERSE_CACHE
    if cached is not None and cached[0] is routes:
        return cached[1]
    index = _build_universe_index(routes)
    _UNIVERSE_CACHE = (routes, index)
    return index


def endpoint_universe() -> tuple[Endpoint, ...]:
    """The complete, deterministic, finite set ``U`` of Muse endpoints."""
    return _universe_index().endpoints


def _is_template_segment(seg: str) -> bool:
    return bool(_TEMPLATE_SEG_RE.match(seg))


def _template_match_score(template_path: str, concrete_path: str) -> int | None:
    """Return count of literal segment matches if ``template_path`` matches ``concrete_path``."""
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
    segments; the earliest in ``U`` order wins a tie."""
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
    """Map any live HTTP ``(method, path)`` to its canonical :class:`Endpoint` in ``U``.

    Exact matches and ``{param}`` template matches return the canonical element
    of ``U`` (e.g. ``GET /v1/audio/speech/voices/narrator`` maps to
    ``Endpoint("GET", "/v1/audio/speech/voices/{name}", "inference", "audio/speech")``),
    so ``principal.allows(ep)`` and ``ep in principal.scope.evaluate()`` are
    identical by construction for every routed endpoint.
    """
    norm_method = method.strip().upper()
    norm_path = _canonical_path(path) if routed else _normalize_path(path)
    index = _universe_index()

    # 1. Exact (method, path) or best (method, template) match in U.
    found = index.exact.get((norm_method, norm_path)) or _best_template(
        (ep for ep in index.templates if ep.method == norm_method), norm_path,
    )
    if found is not None:
        if modality is None or modality == found.modality:
            return found
        return Endpoint(found.method, found.path, found.group, modality=modality)

    # 2. Path-only match in U for an alternate HTTP method.
    alt = index.by_path.get(norm_path) or _best_template(index.templates, norm_path)
    if alt is not None:
        return Endpoint(
            method=norm_method,
            path=alt.path,
            group=alt.group,
            modality=modality if modality is not None else alt.modality,
        )

    # 3. Prefix fallbacks for unlisted group subpaths.
    for prefix, group in _GROUP_PREFIX_FALLBACKS:
        if norm_path == prefix or norm_path.startswith(prefix + "/"):
            return Endpoint(norm_method, norm_path, group, modality=modality)

    return Endpoint(norm_method, norm_path, "inference", modality=modality)


_GROUP_PREFIX_FALLBACKS: tuple[tuple[str, str], ...] = (
    ("/v1/admin", "admin"),
    ("/v1/auth", "auth"),
    ("/v1/telemetry", "telemetry"),
    ("/v1/batches", "batches"),
    ("/v1/models", "discovery"),
)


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
    """One node of a Boolean scope expression over ``U``."""

    prec: int = _PREC_ATOM

    def matches(self, endpoint: Endpoint) -> bool:
        raise NotImplementedError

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
    path: str
    prec: int = _PREC_ATOM

    def matches(self, endpoint: Endpoint) -> bool:
        if self.method is not None and endpoint.method != self.method:
            return False
        return endpoint.path == self.path

    def render(self) -> str:
        if self.method is not None:
            return f"{self.method} {self.path}"
        return self.path


@dataclass(frozen=True)
class _NotNode(_Node):
    child: _Node
    prec: int = _PREC_NOT

    def matches(self, endpoint: Endpoint) -> bool:
        return not self.child.matches(endpoint)

    def render(self) -> str:
        inner = self.child.render()
        if self.child.prec < self.prec:
            return f"~({inner})"
        return f"~{inner}"


@dataclass(frozen=True)
class _AndNode(_Node):
    children: tuple[_Node, ...]
    prec: int = _PREC_AND

    def matches(self, endpoint: Endpoint) -> bool:
        return all(child.matches(endpoint) for child in self.children)

    def render(self) -> str:
        parts: list[str] = []
        for child in self.children:
            rendered = child.render()
            if child.prec < self.prec:
                rendered = f"({rendered})"
            parts.append(rendered)
        return " & ".join(parts)


@dataclass(frozen=True)
class _SubNode(_Node):
    left: _Node
    subtracted: tuple[_Node, ...]
    prec: int = _PREC_SUB

    def matches(self, endpoint: Endpoint) -> bool:
        return self.left.matches(endpoint) and not any(
            child.matches(endpoint) for child in self.subtracted
        )

    def render(self) -> str:
        lhs = self.left.render()
        if self.left.prec < self.prec:
            lhs = f"({lhs})"
        rhs_parts: list[str] = []
        for child in self.subtracted:
            rhs = child.render()
            if child.prec <= self.prec:
                rhs = f"({rhs})"
            rhs_parts.append(rhs)
        return f"{lhs} - " + " - ".join(rhs_parts)


@dataclass(frozen=True)
class _OrNode(_Node):
    children: tuple[_Node, ...]
    prec: int = _PREC_OR

    def matches(self, endpoint: Endpoint) -> bool:
        return any(child.matches(endpoint) for child in self.children)

    def render(self) -> str:
        parts: list[str] = []
        for child in self.children:
            rendered = child.render()
            if child.prec < self.prec:
                rendered = f"({rendered})"
            parts.append(rendered)
        return " | ".join(parts)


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
    lhs = left.children if isinstance(left, _AndNode) else (left,)
    rhs = right.children if isinstance(right, _AndNode) else (right,)
    return _AndNode(lhs + rhs)


def _make_sub(left: _Node, right: _Node) -> _Node:
    if isinstance(left, _EmptyNode) or isinstance(right, _UniversalNode):
        return _EMPTY_NODE
    if isinstance(right, _EmptyNode):
        return left
    if isinstance(left, _SubNode):
        return _SubNode(left.left, (*left.subtracted, right))
    return _SubNode(left, (right,))


def _make_or(left: _Node, right: _Node) -> _Node:
    if isinstance(left, _UniversalNode) or isinstance(right, _UniversalNode):
        return _UNIVERSAL_NODE
    if isinstance(left, _EmptyNode):
        return right
    if isinstance(right, _EmptyNode):
        return left
    lhs = left.children if isinstance(left, _OrNode) else (left,)
    rhs = right.children if isinstance(right, _OrNode) else (right,)
    return _OrNode(lhs + rhs)


def _validate_route(
    method: str | None,
    raw_path: str,
    *,
    allow_unknown_routes: bool = False,
) -> _Node:
    if any(ch in _ROUTE_WILDCARD_CHARS for ch in raw_path):
        raise ScopeSyntaxError(
            f"wildcards are not allowed in route scope {raw_path!r}; "
            "use exact routes from the endpoint universe or modality:<glob>"
        )
    norm_path = _canonical_path(raw_path)
    index = _universe_index()
    if method is not None:
        if (method, norm_path) not in index.exact:
            if allow_unknown_routes:
                return _EMPTY_NODE
            raise ScopeSyntaxError(f"unknown route {method} {norm_path!r}")
    elif norm_path not in index.by_path:
        if allow_unknown_routes:
            return _EMPTY_NODE
        raise ScopeSyntaxError(f"unknown route {norm_path!r}")
    return _RouteNode(method=method, path=norm_path)


@dataclass(frozen=True)
class ScopeExpr:
    """Immutable Boolean set expression over Muse's finite endpoint universe ``U``.

    Evaluates to an exact ``frozenset[Endpoint]`` over ``U``; ``matches``,
    ``evaluate``, ``is_empty``, ``is_universal``, and ``is_subset_of`` are all
    exact set operations.
    """

    raw: str
    _node: _Node

    def matches(self, endpoint: Endpoint) -> bool:
        """Whether this scope grants ``endpoint``."""
        return self._node.matches(endpoint)

    @staticmethod
    def _is_live(universe: Iterable[Endpoint] | None) -> bool:
        return universe is None or universe is _universe_index().endpoints

    def evaluate(
        self,
        universe: Iterable[Endpoint] | None = None,
    ) -> frozenset[Endpoint]:
        """Exact subset of ``universe`` (default: live ``U``) granted by this scope."""
        if self._is_live(universe):
            index = _universe_index()
            cached = self.__dict__.get("_eval_cache")
            if cached is not None and cached[0] is index:
                return cached[1]
            result = frozenset(ep for ep in index.endpoints if self._node.matches(ep))
            object.__setattr__(self, "_eval_cache", (index, result))
            return result
        return frozenset(ep for ep in universe if self._node.matches(ep))

    def is_empty(self, universe: Iterable[Endpoint] | None = None) -> bool:
        return not self.evaluate(universe)

    def is_universal(self, universe: Iterable[Endpoint] | None = None) -> bool:
        if self._is_live(universe):
            return len(self.evaluate()) == len(_universe_index().endpoints)
        u = frozenset(universe)
        return self.evaluate(u) == u

    def is_subset_of(
        self,
        other: ScopeExpr,
        universe: Iterable[Endpoint] | None = None,
    ) -> bool:
        return self.evaluate(universe) <= other.evaluate(universe)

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
                    if len(tokens) > MAX_SCOPE_TOKENS:
                        raise ScopeSyntaxError(
                            f"scope expression exceeds maximum of {MAX_SCOPE_TOKENS} tokens"
                        )
                    continue
            while i < n and text[i] in _IDENT_CHARS:
                i += 1
            tokens.append(_Token("IDENT", text[start:i], start))
            if len(tokens) > MAX_SCOPE_TOKENS:
                raise ScopeSyntaxError(
                    f"scope expression exceeds maximum of {MAX_SCOPE_TOKENS} tokens"
                )
            continue
        raise ScopeSyntaxError(f"unexpected character {ch!r} at position {i}")

    if len(tokens) > MAX_SCOPE_TOKENS:
        raise ScopeSyntaxError(
            f"scope expression exceeds maximum of {MAX_SCOPE_TOKENS} tokens"
        )
    tokens.append(_Token("EOF", "", n))
    return tokens


class _Parser:
    def __init__(
        self,
        tokens: list[_Token],
        named_sets: Mapping[str, Any],
        resolving: frozenset[str],
        *,
        allow_unknown_routes: bool = False,
        depth: int = 0,
    ) -> None:
        self._tokens = tokens
        self._pos = 0
        self._named_sets = named_sets
        self._resolving = resolving
        self._allow_unknown_routes = allow_unknown_routes
        self._depth = depth

    def _enter_depth(self) -> None:
        self._depth += 1
        if self._depth > MAX_SCOPE_DEPTH:
            raise ScopeSyntaxError(
                f"scope expression exceeds maximum nesting depth of {MAX_SCOPE_DEPTH}"
            )

    def _exit_depth(self) -> None:
        self._depth -= 1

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
            self._enter_depth()
            try:
                return _make_not(self._parse_unary())
            finally:
                self._exit_depth()
        return self._parse_atom()

    def _parse_atom(self) -> _Node:
        tok = self._peek()
        if tok.kind == "LPAREN":
            self._advance()
            if self._peek().kind == "RPAREN":
                raise ScopeSyntaxError(f"empty parentheses at position {tok.pos}")
            self._enter_depth()
            try:
                inner = self._parse_union()
            finally:
                self._exit_depth()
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
            return _validate_route(
                None,
                tok.value,
                allow_unknown_routes=self._allow_unknown_routes,
            )

        if tok.kind == "MODALITY":
            self._advance()
            return _ModalityNode(pattern=tok.value)

        if tok.kind == "IDENT":
            self._advance()
            val = tok.value

            # Method-prefixed exact route: e.g. `POST /v1/audio/speech`
            if val.upper() in VALID_METHODS and self._peek().kind == "PATH":
                path_tok = self._advance()
                return _validate_route(
                    val.upper(),
                    path_tok.value,
                    allow_unknown_routes=self._allow_unknown_routes,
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
                self._enter_depth()
                try:
                    expanded = _parse_scope_node(
                        target,
                        named_sets=self._named_sets,
                        resolving=self._resolving | {val},
                        allow_unknown_routes=self._allow_unknown_routes,
                        depth=self._depth,
                    )
                finally:
                    self._exit_depth()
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
    allow_unknown_routes: bool = False,
    depth: int = 0,
) -> _Node:
    if isinstance(spec, ScopeExpr):
        return spec._node

    if depth > MAX_SCOPE_DEPTH:
        raise ScopeSyntaxError(
            f"scope expression exceeds maximum nesting depth of {MAX_SCOPE_DEPTH}"
        )

    sets = named_sets or {}
    named_keys = frozenset(sets.keys())

    if isinstance(spec, str):
        if not spec.strip():
            raise ScopeSyntaxError("empty scope expression")
        tokens = _tokenize(spec, named_keys)
        return _Parser(
            tokens,
            sets,
            resolving,
            allow_unknown_routes=allow_unknown_routes,
            depth=depth,
        ).parse()

    if isinstance(spec, (list, tuple)):
        if len(spec) == 0:
            return _EMPTY_NODE
        if len(spec) > MAX_SCOPE_TOKENS:
            raise ScopeSyntaxError(
                f"scope list exceeds maximum of {MAX_SCOPE_TOKENS} items"
            )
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
                    _parse_scope_node(
                        rest,
                        named_sets=sets,
                        resolving=resolving,
                        allow_unknown_routes=allow_unknown_routes,
                        depth=depth + 1,
                    )
                )
            else:
                positives.append(
                    _parse_scope_node(
                        stripped,
                        named_sets=sets,
                        resolving=resolving,
                        allow_unknown_routes=allow_unknown_routes,
                        depth=depth + 1,
                    )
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
    allow_unknown_routes: bool = False,
) -> ScopeExpr:
    """Parse a scope string or list shorthand into a :class:`ScopeExpr`.

    Raises :class:`ScopeSyntaxError` on invalid syntax, unknown atoms, or
    cyclic named-set references. When ``allow_unknown_routes=True`` (used only
    when hydrating persisted ``auth.db`` rows whose ``github://`` package route
    may have been removed), exact routes no longer in ``U`` evaluate to empty
    rather than raising.
    """
    try:
        node = _parse_scope_node(
            spec,
            named_sets=named_sets,
            allow_unknown_routes=allow_unknown_routes,
        )
        rendered = node.render()
    except RecursionError:
        raise ScopeSyntaxError(
            f"scope expression exceeds maximum nesting depth of {MAX_SCOPE_DEPTH}"
        ) from None
    return ScopeExpr(raw=rendered, _node=node)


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


# --- Principals & TokenSpec ------------------------------------------------


@dataclass(frozen=True)
class TokenSpec:
    """In-memory token descriptor. Always stores ``secret_sha256``, never raw secret."""

    token_id: str
    name: str
    scope: ScopeExpr
    secret_sha256: str
    source: str  # "env" | "config" | "file" | "db" | "derived"
    account_id: str | None = None
    parent_id: str | None = None
    created_at: float | None = None
    expires_at: float | None = None

    def __post_init__(self) -> None:
        if not self.account_id:
            object.__setattr__(self, "account_id", self.token_id)

    def is_expired(self, *, now: float | None = None) -> bool:
        if self.expires_at is None:
            return False
        current = time.time() if now is None else float(now)
        return current >= self.expires_at


@dataclass(frozen=True)
class Principal:
    """Authenticated (or anonymous / invalid) caller identity."""

    id: str
    name: str
    kind: str  # "anonymous" | "token" | "derived" | "invalid"
    scope: ScopeExpr
    account_id: str | None = None
    source: str | None = None
    parent_id: str | None = None
    expires_at: float | None = None
    secret_sha256: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not self.account_id:
            object.__setattr__(self, "account_id", self.id)

    def allows(self, endpoint: Endpoint) -> bool:
        """Whether this caller may invoke ``endpoint``."""
        return self.scope.matches(endpoint)

    def is_universal(self, universe: Iterable[Endpoint] | None = None) -> bool:
        return self.scope.is_universal(universe)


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
        tokens: Sequence[TokenSpec] = (),
        named_sets: Mapping[str, ScopeExpr] | None = None,
        auth_db: AuthDB | None = None,
    ) -> None:
        self.anonymous_scope = anonymous_scope
        self.tokens: tuple[TokenSpec, ...] = tuple(tokens)
        self.named_sets: dict[str, ScopeExpr] = dict(named_sets or {})
        self.auth_db: AuthDB = (
            auth_db if auth_db is not None else get_auth_db()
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
        now: float | None = None,
    ) -> Principal:
        """Resolve an HTTP ``Authorization`` header to a :class:`Principal`.

        An invalid or expired Bearer credential resolves to
        ``Principal(kind="invalid", scope=EMPTY)``.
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
            matched_db = self.auth_db.match(
                presented, now=current, named_sets=self.named_sets,
            )

            if matched_static is not None:
                if (
                    matched_static.account_id
                    and self.auth_db.is_account_disabled(matched_static.account_id)
                ):
                    matched_static = None

            if matched_static is not None:
                return Principal(
                    id=matched_static.token_id,
                    name=matched_static.name,
                    kind="token",
                    scope=matched_static.scope,
                    account_id=matched_static.account_id,
                    source=matched_static.source,
                    parent_id=matched_static.parent_id,
                    expires_at=matched_static.expires_at,
                    secret_sha256=matched_static.secret_sha256,
                )
            if matched_db is not None and matched_db.parent_id:
                # A derived token is only as live as the chain it was
                # attenuated from: every stored ancestor must be active, and
                # a static root (MUSE_TOKEN, tokens.yaml) must still be
                # configured and unexpired.
                chain_active, static_parent = self.auth_db.lineage(
                    matched_db.token_id, now=current,
                )
                if not chain_active or (
                    static_parent is not None
                    and static_parent not in {
                        spec.token_id
                        for spec in self.active_static_tokens(now=current)
                    }
                ):
                    matched_db = None

            if matched_db is not None:
                return Principal(
                    id=matched_db.token_id,
                    name=matched_db.name,
                    kind="derived" if matched_db.source == "derived" else "token",
                    scope=matched_db.scope,
                    account_id=matched_db.account_id,
                    source=matched_db.source,
                    parent_id=matched_db.parent_id,
                    expires_at=matched_db.expires_at,
                )
            return Principal(
                id="invalid",
                name="invalid",
                kind="invalid",
                scope=EMPTY,
                account_id="invalid",
            )

        return Principal(
            id="anonymous",
            name="anonymous",
            kind="anonymous",
            scope=self.anonymous_scope,
            account_id="anonymous",
        )

    def active_static_tokens(self, *, now: float | None = None) -> list[TokenSpec]:
        """Return non-expired static tokens whose ``account_id`` is not disabled in ``auth.db``."""
        current = time.time() if now is None else float(now)
        return [
            spec
            for spec in self.tokens
            if not spec.is_expired(now=current)
            and not (
                spec.account_id
                and self.auth_db.is_account_disabled(spec.account_id)
            )
        ]

    def any_token_allows(
        self,
        endpoint: Endpoint,
        *,
        now: float | None = None,
    ) -> bool:
        """Return ``True`` if at least one active static or DB token grants ``endpoint``."""
        current = time.time() if now is None else float(now)
        for spec in self.tokens:
            if (
                not spec.is_expired(now=current)
                and spec.scope.matches(endpoint)
                and not (
                    spec.account_id
                    and self.auth_db.is_account_disabled(spec.account_id)
                )
            ):
                return True
        return self.auth_db.any_active_allows(
            endpoint, now=current, named_sets=self.named_sets,
        )

    def authorize(
        self,
        endpoint: Endpoint,
        authorization: str | None,
        *,
        now: float | None = None,
    ) -> AuthDecision:
        """Evaluate access for ``endpoint`` and return an :class:`AuthDecision`."""
        principal = self.authenticate(authorization, now=now)
        if principal.allows(endpoint):
            return AuthDecision(
                allowed=True,
                principal=principal,
                status=200,
                code=None,
                message=None,
            )
        # Authenticated caller (valid static or DB/derived token) whose scope
        # excludes this endpoint.
        if principal.kind in ("token", "derived"):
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
        # Closed-by-default: when neither anonymous nor any configured/DB
        # token can unlock this endpoint, surface 503 even if an unauthenticated
        # caller sent an unrecognized Bearer header.
        if (
            not self.anonymous_scope.matches(endpoint)
            and not self.any_token_allows(endpoint, now=now)
        ):
            if endpoint.group == "admin":
                return AuthDecision(
                    allowed=False,
                    principal=principal,
                    status=503,
                    code="admin_disabled",
                    message=(
                        "Admin endpoints require a token "
                        "(MUSE_TOKEN, auth.token, or auth.db)"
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
                        "(MUSE_TOKEN, auth.token, or auth.db)"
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


# --- Policy loading, auth.db & optional tokens.yaml persistence ------------

_AUTH_DB_CACHE_LOCK = threading.RLock()
_AUTH_DB_CACHE: dict[str, AuthDB] = {}
_TOKENS_FILE_CACHE_LOCK = threading.RLock()
_TOKENS_FILE_CACHE: dict[str, tuple[tuple | None, dict[str, Any]]] = {}
# The last policy built and everything it was built from: (inputs, policy).
_POLICY_CACHE: tuple[tuple, AuthPolicy] | None = None


def _resolve_auth_db_path() -> Path:
    raw = config.get("auth.db_path")
    if raw and str(raw).strip():
        return Path(str(raw).strip()).expanduser()
    catalog_dir = Path(config.get("paths.catalog_dir")).expanduser()
    return catalog_dir / "auth.db"


def get_auth_db(*, db_path: str | Path | None = None, create: bool = False) -> AuthDB:
    """Return the process-cached :class:`AuthDB` for ``db_path`` (or configured path)."""
    from muse.core.auth_db import AuthDB

    target = Path(db_path).expanduser() if db_path is not None else _resolve_auth_db_path()
    key = str(target)
    with _AUTH_DB_CACHE_LOCK:
        db = _AUTH_DB_CACHE.get(key)
        if db is None:
            db = AuthDB(target, create=create)
            _AUTH_DB_CACHE[key] = db
        elif create:
            with db._lock:
                db._open_locked(create=True)
        return db


def reset_policy_cache() -> None:
    """Clear the ``tokens.yaml`` cache, built policy cache, and close cached ``AuthDB`` handles."""
    global _POLICY_CACHE
    with _TOKENS_FILE_CACHE_LOCK:
        _TOKENS_FILE_CACHE.clear()
        _POLICY_CACHE = None
    with _AUTH_DB_CACHE_LOCK:
        for db in _AUTH_DB_CACHE.values():
            try:
                db.close()
            except Exception:
                pass
        _AUTH_DB_CACHE.clear()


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


def load_policy(*, auth_db: AuthDB | None = None) -> AuthPolicy:
    """The active :class:`AuthPolicy` from env, config, ``auth.db``, and optional ``tokens.yaml``.

    Called on every request, so the built policy is reused until one of its
    inputs changes: the tokens file's identity, ``auth.token``,
    ``auth.anonymous_scope``, or the bound :class:`AuthDB` instance.
    Token settings are compared by digest. A policy that fails to build is
    never cached, so the error repeats until the file is fixed.
    """
    global _POLICY_CACHE
    tokens_path = _resolve_tokens_file_path()
    muse_token = (config.get("auth.token") or "").strip()
    anonymous_raw = (config.get("auth.anonymous_scope") or "none").strip()
    anonymous_overridden = config.source("auth.anonymous_scope") == "override"
    db = auth_db if auth_db is not None else get_auth_db()
    inputs = (
        str(tokens_path),
        _tokens_file_identity(tokens_path),
        hash_token(muse_token) if muse_token else None,
        anonymous_raw,
        anonymous_overridden,
        id(db),
    )
    cached = _POLICY_CACHE
    if cached is not None and cached[0] == inputs:
        return cached[1]
    policy = _build_policy(
        tokens_path,
        muse_token=muse_token,
        anonymous_raw=anonymous_raw,
        anonymous_overridden=anonymous_overridden,
        auth_db=db,
    )
    _POLICY_CACHE = (inputs, policy)
    return policy


def _build_policy(
    tokens_path: Path,
    *,
    muse_token: str,
    anonymous_raw: str,
    anonymous_overridden: bool = False,
    auth_db: AuthDB,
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

    # 1. MUSE_TOKEN / auth.token -> universal * bootstrap root token
    if muse_token:
        digest = hash_token(muse_token)
        tokens.append(
            TokenSpec(
                token_id=_stable_token_id(digest),
                name="token",
                scope=UNIVERSAL,
                secret_sha256=digest,
                source=_config_source_label("auth.token"),
                account_id="root",
            )
        )

    # 2. Optional tokens.yaml entries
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
            raw_acct = entry.get("account_id") or entry.get("account")
            account_id = str(raw_acct).strip() if raw_acct else token_id
            expires_at = _parse_timestamp(entry.get("expires_at"))
            created_at = _parse_timestamp(entry.get("created_at"))
            tokens.append(
                TokenSpec(
                    token_id=token_id,
                    name=token_name,
                    scope=scope,
                    secret_sha256=digest,
                    source="file",
                    account_id=account_id,
                    created_at=created_at,
                    expires_at=expires_at,
                )
            )

    # 3. anonymous_scope: process-level CLI override (e.g. `muse serve --dev`)
    #    beats tokens.yaml; otherwise tokens.yaml overrides auth.anonymous_scope,
    #    defaulting to closed-by-default ("none").
    if anonymous_overridden:
        anonymous_scope = parse_scope(anonymous_raw or "none", named_sets=raw_sets)
    elif "anonymous" in file_data and file_data["anonymous"] is not None:
        anonymous_scope = parse_scope(file_data["anonymous"], named_sets=raw_sets)
    else:
        anonymous_scope = parse_scope(anonymous_raw or "none", named_sets=raw_sets)

    return AuthPolicy(
        anonymous_scope=anonymous_scope,
        tokens=tokens,
        named_sets=named_sets,
        auth_db=auth_db,
    )


def _format_utc_iso(ts: float) -> str:
    return (
        datetime.datetime.fromtimestamp(ts, tz=datetime.timezone.utc)
        .isoformat()
        .replace("+00:00", "Z")
    )


def write_token_entry(
    tokens_path: Path,
    *,
    name: str,
    scope: str,
    secret_sha256: str,
    account_id: str | None = None,
    expires_at: float | None = None,
) -> Path:
    """Atomically add or update a token entry in ``tokens_path`` with mode ``0o600``."""
    target = Path(tokens_path).expanduser()
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("token name must be non-empty")

    normalized_digest = _normalize_sha256(secret_sha256)
    if normalized_digest is None:
        raise ValueError("secret_sha256 must be a valid sha256:<64-hex> digest")

    clean_account = account_id.strip() if isinstance(account_id, str) and account_id.strip() else None
    parsed_expires = _parse_timestamp(expires_at)
    formatted_expires = _format_utc_iso(parsed_expires) if parsed_expires is not None else None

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
    new_entry: dict[str, Any] = {
        "name": clean_name,
        "sha256": normalized_digest,
        "scope": scope,
    }
    if clean_account is not None:
        new_entry["account_id"] = clean_account
    if formatted_expires is not None:
        new_entry["expires_at"] = formatted_expires

    updated = False
    for idx, item in enumerate(entries):
        if isinstance(item, dict) and item.get("name") == clean_name:
            merged = dict(item)
            merged.pop("secret", None)
            merged.pop("secret_sha256", None)
            merged.pop("account", None)
            merged["name"] = clean_name
            merged["sha256"] = normalized_digest
            merged["scope"] = scope
            if clean_account is not None:
                merged["account_id"] = clean_account
            else:
                merged.pop("account_id", None)
            if formatted_expires is not None:
                merged["expires_at"] = formatted_expires
            else:
                merged.pop("expires_at", None)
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
