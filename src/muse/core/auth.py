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
import hashlib
import logging
import math
import os
import re
import secrets
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from muse.core import config, securefs
from muse.core.discovery import modality_discovery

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


def _normalize_path(path: str) -> str:
    """Normalize an HTTP path: strip query string, ensure leading ``/``, trim trailing ``/``."""
    raw = (path or "/").strip()
    if "?" in raw:
        raw = raw.split("?", 1)[0]
    if not raw.startswith("/"):
        raw = "/" + raw
    if len(raw) > 1 and raw.endswith("/"):
        raw = raw.rstrip("/")
    return raw


@dataclass(frozen=True)
class Endpoint:
    """One element of Muse's finite endpoint universe ``U``."""

    method: str
    path: str
    group: str
    modality: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "method", self.method.strip().upper())
        object.__setattr__(self, "path", _normalize_path(self.path))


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


def endpoint_universe() -> tuple[Endpoint, ...]:
    """Build the complete, deterministic, finite set ``U`` of Muse endpoints.

    Combines static ``discovery``, ``telemetry``, ``submit``, ``auth``, and
    ``admin`` routes with every ``(method, path)`` discovered dynamically from
    :func:`muse.core.discovery.modality_discovery` (tagged ``group="inference"``
    and ``modality=<tag>``).
    """
    out: list[Endpoint] = list(_STATIC_ENDPOINTS)
    seen: set[tuple[str, str]] = {(ep.method, ep.path) for ep in out}

    discovered = modality_discovery()
    for tag in sorted(discovered):
        routes = discovered[tag].get("routes", ())
        for route in routes:
            ep = Endpoint(
                method=route["method"],
                path=route["path"],
                group="inference",
                modality=tag,
            )
            key = (ep.method, ep.path)
            if key not in seen:
                seen.add(key)
                out.append(ep)
    return tuple(out)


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


def classify_endpoint(
    method: str,
    path: str,
    *,
    modality: str | None = None,
) -> Endpoint:
    """Classify any live HTTP ``(method, path)`` into an :class:`Endpoint`.

    Matches static and template paths across ``discovery``, ``telemetry``,
    ``submit``, ``auth``, ``admin``, and every dynamically discovered modality
    route (so e.g. ``GET /v1/audio/speech/voices/narrator`` resolves to
    ``group="inference", modality="audio/speech"``).
    """
    norm_method = method.strip().upper()
    norm_path = _normalize_path(path)
    universe = endpoint_universe()

    # 1. Exact (method, path) match in U.
    for ep in universe:
        if ep.method == norm_method and ep.path == norm_path:
            return Endpoint(
                method=norm_method,
                path=norm_path,
                group=ep.group,
                modality=modality if modality is not None else ep.modality,
            )

    # 2. Best template (method, template_path) match in U.
    best_ep: Endpoint | None = None
    best_score = -1
    for ep in universe:
        if ep.method != norm_method or "{" not in ep.path:
            continue
        score = _template_match_score(ep.path, norm_path)
        if score is not None and score > best_score:
            best_score = score
            best_ep = ep
    if best_ep is not None:
        return Endpoint(
            method=norm_method,
            path=norm_path,
            group=best_ep.group,
            modality=modality if modality is not None else best_ep.modality,
        )

    # 3. Path-only (exact or template) match in U for alternate HTTP methods.
    for ep in universe:
        if ep.path == norm_path:
            return Endpoint(
                method=norm_method,
                path=norm_path,
                group=ep.group,
                modality=modality if modality is not None else ep.modality,
            )
    for ep in universe:
        if "{" not in ep.path:
            continue
        score = _template_match_score(ep.path, norm_path)
        if score is not None and score > best_score:
            best_score = score
            best_ep = ep
    if best_ep is not None:
        return Endpoint(
            method=norm_method,
            path=norm_path,
            group=best_ep.group,
            modality=modality if modality is not None else best_ep.modality,
        )

    # 4. Prefix fallbacks for unlisted group subpaths.
    if norm_path == "/v1/admin" or norm_path.startswith("/v1/admin/"):
        return Endpoint(norm_method, norm_path, "admin", modality=modality)
    if norm_path == "/v1/auth" or norm_path.startswith("/v1/auth/"):
        return Endpoint(norm_method, norm_path, "auth", modality=modality)
    if norm_path == "/v1/telemetry" or norm_path.startswith("/v1/telemetry/"):
        return Endpoint(norm_method, norm_path, "telemetry", modality=modality)
    if norm_path == "/v1/submit" or norm_path.startswith("/v1/submit/"):
        return Endpoint(norm_method, norm_path, "submit", modality=modality)
    if norm_path == "/v1/models" or norm_path.startswith("/v1/models/"):
        return Endpoint(norm_method, norm_path, "discovery", modality=modality)

    return Endpoint(norm_method, norm_path, "inference", modality=modality)


# --- Path & glob matching --------------------------------------------------


def _has_glob(text: str) -> bool:
    return any(ch in text for ch in ("*", "?", "["))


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


def _pattern_with_templates_to_regex(pattern: str) -> re.Pattern[str]:
    parts: list[str] = []
    for piece in _TEMPLATE_PART_RE.split(pattern):
        if not piece:
            continue
        if _is_template_segment(piece):
            parts.append("[^/]+")
        else:
            parts.append(_glob_chunk_to_regex(piece))
    return re.compile("^" + "".join(parts) + "$")


def _path_matches(pattern: str, target: str) -> bool:
    """Match a route pattern against a concrete or template endpoint path.

    Supports:
    - exact path equality,
    - ``fnmatchcase`` globs (``/v1/audio/*``, ``/v1/audio/speech/voices*``),
    - template segments ``{param}`` matching any single non-empty segment in
      either direction (so a concrete scope ``/v1/audio/speech/voices/narrator``
      is non-empty against ``U``'s ``/v1/audio/speech/voices/{name}`` while
      still rejecting ``/v1/audio/speech/voices/other`` at request time), and
    - mixed template + glob patterns (e.g. ``/v1/submit/{batch_id}/*``).
    """
    pat = _normalize_path(pattern)
    tgt = _normalize_path(target)
    if pat == tgt:
        return True

    pat_glob = _has_glob(pat)
    pat_tpl = "{" in pat
    tgt_tpl = "{" in tgt

    if pat_glob and not pat_tpl:
        if fnmatch.fnmatchcase(tgt, pat):
            return True

    if pat_tpl:
        if _pattern_with_templates_to_regex(pat).match(tgt):
            return True

    if tgt_tpl:
        # Symmetric segment check when evaluating against a template path in U.
        p_segs = pat.split("/")
        t_segs = tgt.split("/")
        if len(p_segs) == len(t_segs):
            matched = True
            for p_seg, t_seg in zip(p_segs, t_segs):
                if _is_template_segment(p_seg) or _is_template_segment(t_seg):
                    if not p_seg or not t_seg:
                        matched = False
                        break
                elif not fnmatch.fnmatchcase(t_seg, p_seg):
                    matched = False
                    break
            if matched:
                return True

    return False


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
    path_pattern: str
    prec: int = _PREC_ATOM

    def matches(self, endpoint: Endpoint) -> bool:
        if self.method is not None and endpoint.method != self.method:
            return False
        return _path_matches(self.path_pattern, endpoint.path)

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


@dataclass(frozen=True)
class ScopeExpr:
    """Immutable Boolean set expression over Muse's endpoint universe ``U``."""

    raw: str
    _node: _Node

    def matches(self, endpoint: Endpoint) -> bool:
        return self._node.matches(endpoint)

    def evaluate(
        self,
        universe: Iterable[Endpoint] | None = None,
    ) -> frozenset[Endpoint]:
        u = endpoint_universe() if universe is None else universe
        return frozenset(ep for ep in u if self._node.matches(ep))

    def is_empty(self, universe: Iterable[Endpoint] | None = None) -> bool:
        u = endpoint_universe() if universe is None else universe
        return not any(self._node.matches(ep) for ep in u)

    def is_universal(self, universe: Iterable[Endpoint] | None = None) -> bool:
        u = endpoint_universe() if universe is None else universe
        return all(self._node.matches(ep) for ep in u)

    def is_subset_of(
        self,
        other: ScopeExpr,
        universe: Iterable[Endpoint] | None = None,
    ) -> bool:
        u = endpoint_universe() if universe is None else universe
        return all(other.matches(ep) for ep in u if self._node.matches(ep))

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
            return _RouteNode(method=None, path_pattern=_normalize_path(tok.value))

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
                    path_pattern=_normalize_path(path_tok.value),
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
        return self.scope.matches(endpoint)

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
        """Constant-time scan over active non-expired derived tokens."""
        current = time.time() if now is None else float(now)
        with self._lock:
            self._prune_unlocked(current)
            snapshot = tuple(self._tokens.values())

        matched: TokenSpec | None = None
        for spec in snapshot:
            if verify_secret(presented, secret_sha256=spec.secret_sha256):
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
            for spec in self.tokens:
                if verify_secret(presented, secret_sha256=spec.secret_sha256):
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


def get_derived_store() -> DerivedTokenStore:
    """Return the process-wide default :class:`DerivedTokenStore`."""
    return _DEFAULT_DERIVED_STORE


def reset_policy_cache() -> None:
    """Clear the ``tokens.yaml`` mtime/identity cache (test seam)."""
    with _TOKENS_FILE_CACHE_LOCK:
        _TOKENS_FILE_CACHE.clear()


def _resolve_tokens_file_path() -> Path:
    raw: str | None = None
    if "auth.tokens_file" in config.SETTINGS_BY_KEY:
        raw = config.get("auth.tokens_file")
    else:
        raw = os.environ.get("MUSE_TOKENS_FILE")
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


def load_policy(*, derived_store: DerivedTokenStore | None = None) -> AuthPolicy:
    """Build the active :class:`AuthPolicy` from env, config, and ``tokens.yaml``."""
    tokens_path = _resolve_tokens_file_path()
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
    muse_token = (os.environ.get("MUSE_TOKEN") or "").strip()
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
    admin_token = (config.get("admin.token") or "").strip()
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
    inference_token = (config.get("server.inference_token") or "").strip()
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
        derived_store=derived_store if derived_store is not None else get_derived_store(),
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
