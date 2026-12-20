"""Isolated ``0600`` SQLite WAL store for Muse accounts and bearer tokens.

Stores account state and SHA-256 token hashes (never raw secrets) in
``<catalog_dir>/auth.db`` (or ``auth.db_path`` / ``MUSE_AUTH_DB``).

Design properties:
- **0600 permissions**: the database file is created with ``O_CREAT`` mode
  ``0o600``, and the database plus its ``-wal``/``-shm`` sidecars are tightened
  to ``0o600`` on open and after every committed write transaction.
- **WAL + BEGIN IMMEDIATE**: concurrent readers (HTTP gateway workers, CLI,
  SSE ticket checks) never block writers, and multi-statement mutations
  (account disable, recursive cascade revocation) serialize atomically via
  reentrant ``BEGIN IMMEDIATE`` transactions.
- **Durable delegation & cascade revocation**: derived tokens persist across
  ``auto_reload_on_idle`` / server restarts, inherit their parent's
  ``account_id``, and cascade-revoke transitively via a recursive CTE while
  zeroing ``secret_sha256 = NULL``.
- **Import-light**: stdlib + :mod:`muse.core.auth` only (never imports
  ``fastapi``, ``httpx``, or ML packages).
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
import logging
import math
import os
from pathlib import Path
import secrets
import sqlite3
import stat
import threading
import time
from typing import Any

from muse.core import securefs
from muse.core.auth import (
    EMPTY,
    Endpoint,
    Principal,
    ScopeExpr,
    ScopeSyntaxError,
    TokenSpec,
    _UniverseIndex,
    _normalize_sha256,
    _presented_digest,
    _universe_index,
    generate_token,
    hash_token,
    parse_scope,
)

logger = logging.getLogger("muse.auth_db")

AUTH_SCHEMA_VERSION = 1
ROOT_ACCOUNT_ID = "root"

_CONNECTION_PRAGMAS = (
    "PRAGMA journal_mode=WAL",
    "PRAGMA synchronous=NORMAL",
    "PRAGMA busy_timeout=5000",
    "PRAGMA foreign_keys=ON",
)

_AUTH_SCHEMA = """
BEGIN IMMEDIATE;

CREATE TABLE IF NOT EXISTS accounts (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    created_at  REAL NOT NULL,
    disabled_at REAL
);

INSERT OR IGNORE INTO accounts (id, name, created_at, disabled_at)
VALUES ('root', 'root', 0.0, NULL);

CREATE TABLE IF NOT EXISTS tokens (
    token_id      TEXT PRIMARY KEY,
    account_id    TEXT NOT NULL REFERENCES accounts(id),
    parent_id     TEXT,
    name          TEXT NOT NULL,
    scope         TEXT NOT NULL,
    secret_sha256 TEXT UNIQUE,
    source        TEXT NOT NULL,
    created_at    REAL NOT NULL,
    expires_at    REAL,
    revoked_at    REAL
);

CREATE INDEX IF NOT EXISTS idx_tokens_account ON tokens(account_id);
CREATE INDEX IF NOT EXISTS idx_tokens_parent ON tokens(parent_id);

PRAGMA user_version = 1;
COMMIT;
"""


class AuthDBError(ValueError):
    """Base error for :class:`AuthDB` mutations."""


class AccountDisabledError(AuthDBError):
    """Raised when issuing or deriving a token for a disabled account."""


class ParentTokenInactiveError(AuthDBError):
    """Raised when deriving from a revoked, expired, or invalid parent token."""


class TokenConflictError(AuthDBError):
    """Raised when attempting to create a token with an existing ``token_id`` or digest."""


def _tighten_private_file(path: Path, *, label: str) -> None:
    try:
        fd = securefs.open_regular_file(
            path,
            os.O_RDONLY,
            error=AuthDBError,
            label=label,
            require_single_link=True,
        )
    except FileNotFoundError:
        return
    try:
        if os.name == "posix":
            os.fchmod(fd, securefs.PRIVATE_FILE_MODE)
    finally:
        os.close(fd)


def _parse_persisted_scope(
    raw_scope: str,
    *,
    token_id: str | None = None,
    named_sets: Mapping[str, Any] | None = None,
) -> ScopeExpr:
    try:
        return parse_scope(
            raw_scope,
            named_sets=named_sets,
            allow_unknown_routes=True,
        )
    except ScopeSyntaxError as exc:
        logger.warning(
            "auth.db token %s has unparseable persisted scope %r (%s); "
            "treating as empty scope",
            token_id or "<active>",
            raw_scope,
            exc,
        )
        return EMPTY


def _hydrate_token(
    row: sqlite3.Row,
    *,
    named_sets: Mapping[str, Any] | None = None,
) -> TokenSpec:
    scope = _parse_persisted_scope(
        str(row["scope"]),
        token_id=str(row["token_id"]),
        named_sets=named_sets,
    )
    return TokenSpec(
        token_id=str(row["token_id"]),
        name=str(row["name"]),
        scope=scope,
        secret_sha256=str(row["secret_sha256"] or ""),
        source=str(row["source"]),
        account_id=str(row["account_id"]),
        parent_id=str(row["parent_id"]) if row["parent_id"] is not None else None,
        created_at=float(row["created_at"]) if row["created_at"] is not None else None,
        expires_at=float(row["expires_at"]) if row["expires_at"] is not None else None,
    )


@dataclass(frozen=True)
class _ActiveScopeCache:
    version_key: tuple[tuple[int, int] | None, int, int]
    universe_index: _UniverseIndex
    named_sets_key: tuple[tuple[str, str], ...]
    built_at: float
    next_expires_at: float | None
    allowed_endpoints: frozenset[Endpoint]
    union_scope: ScopeExpr


class AuthDB:
    """Dedicated ``0600`` SQLite WAL store for Muse accounts and bearer tokens."""

    def __init__(self, db_path: str | Path, *, create: bool = True) -> None:
        self.db_path = Path(db_path).expanduser()
        self._lock = threading.RLock()
        self._tx_depth = 0
        self._conn: sqlite3.Connection | None = None
        self._db_inode: tuple[int, int] | None = None
        self._write_version: int = 0
        self._active_scope_cache: _ActiveScopeCache | None = None
        self._disabled_accounts_cache: (
            tuple[tuple[tuple[int, int] | None, int, int], frozenset[str]] | None
        ) = None
        if create or self.db_path.exists() or self.db_path.is_symlink():
            self._open_locked(create=create)

    def _invalidate_caches_locked(self) -> None:
        self._active_scope_cache = None
        self._disabled_accounts_cache = None

    def _close_conn_locked(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            finally:
                self._conn = None
                self._db_inode = None
                self._write_version += 1
                self._invalidate_caches_locked()

    def _tighten_sidecars(self) -> None:
        for suffix in ("-wal", "-shm"):
            sidecar = Path(f"{self.db_path}{suffix}")
            _tighten_private_file(sidecar, label=f"auth.db{suffix}")

    def _ensure_private_modes(self) -> None:
        _tighten_private_file(self.db_path, label="auth.db")
        self._tighten_sidecars()

    def _open_locked(self, *, create: bool) -> sqlite3.Connection | None:
        if self._conn is not None:
            if self._tx_depth > 0:
                return self._conn
            try:
                st = os.lstat(self.db_path)
            except OSError:
                self._close_conn_locked()
            else:
                if (
                    stat.S_ISREG(st.st_mode)
                    and self._db_inode is not None
                    and (st.st_dev, st.st_ino) == self._db_inode
                ):
                    return self._conn
                self._close_conn_locked()

        if create:
            securefs.ensure_directory(
                self.db_path.parent,
                error=AuthDBError,
                label="auth.db directory",
                private=True,
            )
        elif not securefs.validate_directory(
            self.db_path.parent,
            error=AuthDBError,
            label="auth.db directory",
            private=False,
            missing_ok=True,
        ):
            return None

        try:
            fd = securefs.open_regular_file(
                self.db_path,
                os.O_CREAT | os.O_RDWR if create else os.O_RDWR,
                error=AuthDBError,
                label="auth.db",
                mode=securefs.PRIVATE_FILE_MODE if create else None,
                require_single_link=True,
            )
        except FileNotFoundError:
            if not create:
                return None
            raise
        try:
            info = os.fstat(fd)
            opened_inode = (info.st_dev, info.st_ino)
            if os.name == "posix":
                os.fchmod(fd, securefs.PRIVATE_FILE_MODE)
        finally:
            os.close(fd)

        # Validate and tighten any pre-existing WAL/SHM sidecars before SQLite
        # opens or mmaps them.
        self._tighten_sidecars()

        conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            timeout=10.0,
            isolation_level=None,
        )
        conn.row_factory = sqlite3.Row
        try:
            for pragma in _CONNECTION_PRAGMAS:
                conn.execute(pragma)
            version = int(conn.execute("PRAGMA user_version").fetchone()[0])
            if version == 0:
                conn.executescript(_AUTH_SCHEMA)
            elif version != AUTH_SCHEMA_VERSION:
                raise RuntimeError(
                    f"Incompatible Muse auth.db schema version {version} "
                    f"(expected {AUTH_SCHEMA_VERSION})"
                )
            self._conn = conn
            self._db_inode = opened_inode
            self._write_version += 1
            self._invalidate_caches_locked()
            self._ensure_private_modes()
            return conn
        except BaseException:
            conn.close()
            raise

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Reentrant serialized ``BEGIN IMMEDIATE`` write transaction."""
        with self._lock:
            conn = self._open_locked(create=True)
            assert conn is not None
            is_outer = self._tx_depth == 0
            self._tx_depth += 1
            started_tx = False
            try:
                if is_outer and not conn.in_transaction:
                    conn.execute("BEGIN IMMEDIATE")
                    started_tx = True
                yield conn
                if is_outer and (started_tx or conn.in_transaction):
                    conn.commit()
                    self._write_version += 1
                    self._invalidate_caches_locked()
                    self._ensure_private_modes()
            except BaseException:
                if is_outer and (started_tx or conn.in_transaction):
                    try:
                        conn.rollback()
                    except sqlite3.Error:
                        pass
                raise
            finally:
                self._tx_depth -= 1

    def close(self) -> None:
        with self._lock:
            self._close_conn_locked()

    def _version_key_locked(
        self, conn: sqlite3.Connection,
    ) -> tuple[tuple[int, int] | None, int, int]:
        data_version = int(conn.execute("PRAGMA data_version").fetchone()[0])
        return (self._db_inode, self._write_version, data_version)

    def _disabled_accounts_locked(
        self,
        conn: sqlite3.Connection,
        version_key: tuple[tuple[int, int] | None, int, int],
    ) -> frozenset[str]:
        cached = self._disabled_accounts_cache
        if cached is not None and cached[0] == version_key:
            return cached[1]
        rows = conn.execute(
            "SELECT id FROM accounts WHERE disabled_at IS NOT NULL"
        ).fetchall()
        disabled = frozenset(str(r["id"]) for r in rows)
        self._disabled_accounts_cache = (version_key, disabled)
        return disabled

    # --- Accounts ----------------------------------------------------------

    def _ensure_account_locked(
        self,
        conn: sqlite3.Connection,
        account_id: str,
        *,
        name: str | None = None,
        now: float,
    ) -> dict[str, Any]:
        aid = account_id.strip()
        if not aid:
            raise AuthDBError("account_id must be non-empty")
        row = conn.execute(
            "SELECT id, name, created_at, disabled_at FROM accounts WHERE id = ?",
            (aid,),
        ).fetchone()
        if row is None:
            display = (name or aid).strip() or aid
            conn.execute(
                "INSERT INTO accounts (id, name, created_at, disabled_at) "
                "VALUES (?, ?, ?, NULL)",
                (aid, display, now),
            )
            return {
                "id": aid,
                "name": display,
                "created_at": now,
                "disabled_at": None,
            }
        if row["disabled_at"] is not None:
            raise AccountDisabledError(f"Account {aid!r} is disabled")
        return {
            "id": str(row["id"]),
            "name": str(row["name"]),
            "created_at": float(row["created_at"]),
            "disabled_at": None,
        }

    def ensure_account(
        self,
        account_id: str,
        *,
        name: str | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Create ``account_id`` if missing, or raise if it is disabled."""
        current = time.time() if now is None else float(now)
        with self.transaction() as conn:
            return self._ensure_account_locked(conn, account_id, name=name, now=current)

    def get_account(self, account_id: str) -> dict[str, Any] | None:
        with self._lock:
            conn = self._open_locked(create=False)
            if conn is None:
                return None
            row = conn.execute(
                "SELECT id, name, created_at, disabled_at FROM accounts WHERE id = ?",
                (account_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "id": str(row["id"]),
            "name": str(row["name"]),
            "created_at": float(row["created_at"]),
            "disabled_at": float(row["disabled_at"]) if row["disabled_at"] is not None else None,
        }

    def is_account_disabled(self, account_id: str) -> bool:
        """Return ``True`` iff ``account_id`` exists in ``auth.db`` and is disabled."""
        aid = account_id.strip()
        if not aid:
            return False
        with self._lock:
            conn = self._open_locked(create=False)
            if conn is None:
                return False
            version_key = self._version_key_locked(conn)
            disabled = self._disabled_accounts_locked(conn, version_key)
        return aid in disabled

    def list_accounts(self, *, now: float | None = None) -> list[dict[str, Any]]:
        """List accounts alongside active (non-revoked, non-expired) token counts."""
        current = time.time() if now is None else float(now)
        with self._lock:
            conn = self._open_locked(create=False)
            if conn is None:
                return []
            rows = conn.execute(
                """
                SELECT a.id, a.name, a.created_at, a.disabled_at,
                       COUNT(t.token_id) AS active_tokens
                FROM accounts a
                LEFT JOIN tokens t
                  ON t.account_id = a.id
                 AND t.revoked_at IS NULL
                 AND a.disabled_at IS NULL
                 AND t.secret_sha256 IS NOT NULL
                 AND (t.expires_at IS NULL OR t.expires_at > ?)
                GROUP BY a.id
                ORDER BY a.id ASC
                """,
                (current,),
            ).fetchall()
        return [
            {
                "id": str(r["id"]),
                "name": str(r["name"]),
                "created_at": float(r["created_at"]),
                "disabled_at": float(r["disabled_at"]) if r["disabled_at"] is not None else None,
                "active_tokens": int(r["active_tokens"]),
            }
            for r in rows
        ]

    def disable_account(
        self,
        account_id: str,
        *,
        now: float | None = None,
    ) -> list[str]:
        """Disable ``account_id`` and atomically revoke all its active tokens."""
        aid = account_id.strip()
        if aid == ROOT_ACCOUNT_ID:
            raise AuthDBError("Cannot disable the root account")
        current = time.time() if now is None else float(now)
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT disabled_at FROM accounts WHERE id = ?",
                (aid,),
            ).fetchone()
            if row is None:
                return []
            conn.execute(
                "UPDATE accounts SET disabled_at = ? WHERE id = ? AND disabled_at IS NULL",
                (current, aid),
            )
            active_rows = conn.execute(
                """
                SELECT token_id FROM tokens
                WHERE account_id = ? AND revoked_at IS NULL
                ORDER BY created_at ASC, token_id ASC
                """,
                (aid,),
            ).fetchall()
            active_ids = [str(r["token_id"]) for r in active_rows]
            if active_ids:
                conn.execute(
                    """
                    UPDATE tokens
                    SET secret_sha256 = NULL, revoked_at = ?
                    WHERE account_id = ? AND revoked_at IS NULL
                    """,
                    (current, aid),
                )
            return active_ids

    # --- Tokens ------------------------------------------------------------

    def issue_token(
        self,
        *,
        name: str,
        scope: str | ScopeExpr,
        account_id: str | None = None,
        token_id: str | None = None,
        parent_id: str | None = None,
        raw_token: str | None = None,
        secret_sha256: str | None = None,
        source: str = "db",
        created_at: float | None = None,
        expires_at: float | None = None,
        named_sets: Mapping[str, Any] | None = None,
    ) -> tuple[str | None, TokenSpec]:
        """Insert a new token (generating a fresh secret unless provided) under ``account_id``."""
        clean_name = name.strip()
        if not clean_name:
            raise AuthDBError("token name must be non-empty")

        parsed_scope = (
            scope if isinstance(scope, ScopeExpr)
            else parse_scope(scope, named_sets=named_sets)
        )

        issued_raw: str | None = raw_token
        if secret_sha256 is not None:
            digest = _normalize_sha256(secret_sha256)
            if digest is None:
                raise AuthDBError("secret_sha256 must be a valid sha256:<64-hex> digest")
        elif raw_token is not None:
            if not raw_token:
                raise AuthDBError("raw_token must be non-empty")
            digest = hash_token(raw_token)
        else:
            issued_raw = generate_token(derived=(source == "derived"))
            digest = hash_token(issued_raw)

        current = time.time() if created_at is None else float(created_at)
        tid = (token_id or f"tok_{secrets.token_hex(6)}").strip()
        if not tid:
            raise AuthDBError("token_id must be non-empty")
        aid = (account_id or tid).strip()

        with self.transaction() as conn:
            if conn.execute(
                "SELECT 1 FROM tokens WHERE token_id = ?", (tid,)
            ).fetchone():
                raise TokenConflictError(f"Token {tid!r} already exists")
            self._ensure_account_locked(conn, aid, name=clean_name, now=current)
            try:
                conn.execute(
                    """
                    INSERT INTO tokens (
                        token_id, account_id, parent_id, name, scope,
                        secret_sha256, source, created_at, expires_at, revoked_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
                    """,
                    (
                        tid,
                        aid,
                        parent_id,
                        clean_name,
                        parsed_scope.raw,
                        digest,
                        source,
                        current,
                        expires_at,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise TokenConflictError(f"Duplicate token credential or id: {tid!r}") from exc

        spec = TokenSpec(
            token_id=tid,
            name=clean_name,
            scope=parsed_scope,
            secret_sha256=digest,
            source=source,
            account_id=aid,
            parent_id=parent_id,
            created_at=current,
            expires_at=expires_at,
        )
        return issued_raw, spec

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
        """Mint and persist an attenuated child token inheriting ``parent.account_id``.

        - Effective scope is ``parent.scope & requested_scope`` (never escalates).
        - Rejects empty resulting scope with ``ValueError("derived scope is empty")``.
        - Caps ``expires_at`` by ``max_ttl_seconds`` and ``parent.expires_at``.
        - Inherits ``parent.account_id`` (falling back to ``parent.id``).
        - Returns ``(raw_token, spec)``; the raw token is never persisted.
        """
        if parent.kind == "invalid":
            raise ParentTokenInactiveError("cannot derive from an invalid principal")
        if not math.isfinite(ttl_seconds) or ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive and finite")
        if not math.isfinite(max_ttl_seconds) or max_ttl_seconds <= 0:
            raise ValueError("max_ttl_seconds must be positive and finite")

        current = time.time() if now is None else float(now)
        if parent.expires_at is not None and current >= parent.expires_at:
            raise ParentTokenInactiveError("parent token is expired")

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
        account_id = (parent.account_id or parent.id).strip()

        with self.transaction() as conn:
            if parent.kind == "derived" or parent.source in ("db", "derived"):
                parent_row = conn.execute(
                    """
                    SELECT t.revoked_at, t.expires_at, a.disabled_at
                    FROM tokens t
                    JOIN accounts a ON a.id = t.account_id
                    WHERE t.token_id = ?
                    """,
                    (parent.id,),
                ).fetchone()
                if parent_row is None or parent_row["revoked_at"] is not None:
                    raise ParentTokenInactiveError("parent token is revoked or expired")
                if parent_row["disabled_at"] is not None:
                    raise AccountDisabledError(f"Account {account_id!r} is disabled")
                if (
                    parent_row["expires_at"] is not None
                    and current >= float(parent_row["expires_at"])
                ):
                    raise ParentTokenInactiveError("parent token is revoked or expired")

            self._ensure_account_locked(conn, account_id, name=parent.name, now=current)
            conn.execute(
                """
                INSERT INTO tokens (
                    token_id, account_id, parent_id, name, scope,
                    secret_sha256, source, created_at, expires_at, revoked_at
                )
                VALUES (?, ?, ?, ?, ?, ?, 'derived', ?, ?, NULL)
                """,
                (
                    token_id,
                    account_id,
                    parent.id,
                    token_name,
                    effective_scope.raw,
                    digest,
                    current,
                    expires_at,
                ),
            )

        spec = TokenSpec(
            token_id=token_id,
            name=token_name,
            scope=effective_scope,
            secret_sha256=digest,
            source="derived",
            account_id=account_id,
            parent_id=parent.id,
            created_at=current,
            expires_at=expires_at,
        )
        return raw_token, spec

    def match(
        self,
        presented: str,
        *,
        now: float | None = None,
        named_sets: Mapping[str, Any] | None = None,
    ) -> TokenSpec | None:
        """Identify an active, non-revoked, non-expired token from an enabled account."""
        digest_bytes = _presented_digest(presented)
        if digest_bytes is None:
            return None
        digest = digest_bytes.decode("utf-8")
        current = time.time() if now is None else float(now)

        with self._lock:
            conn = self._open_locked(create=False)
            if conn is None:
                return None
            row = conn.execute(
                """
                SELECT t.token_id, t.account_id, t.parent_id, t.name, t.scope,
                       t.secret_sha256, t.source, t.created_at, t.expires_at
                FROM tokens t
                JOIN accounts a ON a.id = t.account_id
                WHERE t.secret_sha256 = ?
                  AND t.revoked_at IS NULL
                  AND a.disabled_at IS NULL
                """,
                (digest,),
            ).fetchone()

        if row is None:
            return None
        stored = str(row["secret_sha256"] or "")
        if not secrets.compare_digest(digest_bytes, stored.encode("utf-8")):
            return None
        if row["expires_at"] is not None and current >= float(row["expires_at"]):
            return None
        return _hydrate_token(row, named_sets=named_sets)

    def get_token(
        self,
        token_id: str,
        *,
        include_inactive: bool = False,
        now: float | None = None,
        named_sets: Mapping[str, Any] | None = None,
    ) -> TokenSpec | None:
        """Fetch token metadata by ``token_id`` (active-only by default)."""
        current = time.time() if now is None else float(now)
        with self._lock:
            conn = self._open_locked(create=False)
            if conn is None:
                return None
            if include_inactive:
                row = conn.execute(
                    """
                    SELECT t.token_id, t.account_id, t.parent_id, t.name, t.scope,
                           t.secret_sha256, t.source, t.created_at, t.expires_at
                    FROM tokens t
                    WHERE t.token_id = ?
                    """,
                    (token_id,),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT t.token_id, t.account_id, t.parent_id, t.name, t.scope,
                           t.secret_sha256, t.source, t.created_at, t.expires_at
                    FROM tokens t
                    JOIN accounts a ON a.id = t.account_id
                    WHERE t.token_id = ?
                      AND t.revoked_at IS NULL
                      AND a.disabled_at IS NULL
                      AND (t.expires_at IS NULL OR t.expires_at > ?)
                    """,
                    (token_id, current),
                ).fetchone()
        if row is None:
            return None
        return _hydrate_token(row, named_sets=named_sets)

    def is_active(self, token_id: str, *, now: float | None = None) -> bool:
        """Return ``True`` iff ``token_id`` exists, is unrevoked, unexpired, and its account is enabled."""
        current = time.time() if now is None else float(now)
        with self._lock:
            conn = self._open_locked(create=False)
            if conn is None:
                return False
            row = conn.execute(
                """
                SELECT 1
                FROM tokens t
                JOIN accounts a ON a.id = t.account_id
                WHERE t.token_id = ?
                  AND t.revoked_at IS NULL
                  AND a.disabled_at IS NULL
                  AND (t.expires_at IS NULL OR t.expires_at > ?)
                LIMIT 1
                """,
                (token_id, current),
            ).fetchone()
        return row is not None

    def lineage(
        self, token_id: str, *, now: float | None = None,
    ) -> tuple[bool, str | None]:
        """Walk ``token_id`` up its ``parent_id`` chain inside ``auth.db``.

        Returns ``(all_active, external_parent_id)``. ``all_active`` is False
        when the token or any stored ancestor is missing, revoked, expired or
        belongs to a disabled account, or when the chain is longer than 64
        links. ``external_parent_id`` is the parent of the topmost stored row
        when that parent is not itself a row here (a static token from
        ``MUSE_TOKEN`` or ``tokens.yaml``), else ``None``.
        """
        current = time.time() if now is None else float(now)
        with self._lock:
            conn = self._open_locked(create=False)
            if conn is None:
                return False, None
            rows = conn.execute(
                """
                WITH RECURSIVE up(id, parent_id, depth) AS (
                    SELECT token_id, parent_id, 0 FROM tokens WHERE token_id = ?
                    UNION ALL
                    SELECT t.token_id, t.parent_id, up.depth + 1
                    FROM tokens t JOIN up ON t.token_id = up.parent_id
                    WHERE up.depth < 64
                )
                SELECT up.id, up.parent_id, up.depth,
                       (t.revoked_at IS NULL
                        AND a.disabled_at IS NULL
                        AND (t.expires_at IS NULL OR t.expires_at > ?)) AS active
                FROM up
                JOIN tokens t ON t.token_id = up.id
                JOIN accounts a ON a.id = t.account_id
                ORDER BY up.depth
                """,
                (token_id, current),
            ).fetchall()
        if not rows or len(rows) > 64:
            return False, None
        all_active = all(bool(row["active"]) for row in rows)
        top_parent = rows[-1]["parent_id"]
        return all_active, (str(top_parent) if top_parent else None)

    def owns_token(
        self,
        owner_id: str,
        token_id: str,
        *,
        now: float | None = None,
    ) -> bool:
        """Return ``True`` iff active ``token_id`` is ``owner_id`` or a descendant of it.

        Operates purely on IDs and active state without parsing stored scopes.
        """
        current = time.time() if now is None else float(now)
        with self._lock:
            conn = self._open_locked(create=False)
            if conn is None:
                return False
            row = conn.execute(
                """
                WITH RECURSIVE tree(id) AS (
                    SELECT token_id FROM tokens WHERE token_id = ? OR parent_id = ?
                    UNION
                    SELECT t.token_id FROM tokens t JOIN tree tr ON t.parent_id = tr.id
                )
                SELECT 1
                FROM tokens t
                JOIN accounts a ON a.id = t.account_id
                WHERE t.token_id = ?
                  AND t.token_id IN (SELECT id FROM tree)
                  AND t.revoked_at IS NULL
                  AND a.disabled_at IS NULL
                  AND (t.expires_at IS NULL OR t.expires_at > ?)
                LIMIT 1
                """,
                (owner_id, owner_id, token_id, current),
            ).fetchone()
        return row is not None

    def revoke(self, token_id: str, *, now: float | None = None) -> list[str]:
        """Atomically revoke ``token_id`` and recursively cascade-revoke all descendants."""
        current = time.time() if now is None else float(now)
        with self.transaction() as conn:
            rows = conn.execute(
                """
                WITH RECURSIVE tree(id) AS (
                    SELECT token_id FROM tokens WHERE token_id = ?
                    UNION
                    SELECT t.token_id FROM tokens t JOIN tree tr ON t.parent_id = tr.id
                )
                SELECT token_id FROM tokens
                WHERE token_id IN (SELECT id FROM tree)
                  AND revoked_at IS NULL
                ORDER BY created_at ASC, token_id ASC
                """,
                (token_id,),
            ).fetchall()
            ids = [str(r["token_id"]) for r in rows]
            if not ids:
                return []
            placeholders = ",".join("?" for _ in ids)
            conn.execute(
                f"""
                UPDATE tokens
                SET secret_sha256 = NULL, revoked_at = ?
                WHERE token_id IN ({placeholders})
                """,
                (current, *ids),
            )
            if token_id in ids:
                return [token_id] + [tid for tid in ids if tid != token_id]
            return ids

    def any_active_allows(
        self,
        endpoint: Endpoint,
        *,
        now: float | None = None,
        named_sets: Mapping[str, Any] | None = None,
    ) -> bool:
        """Return ``True`` if at least one active DB token grants ``endpoint``.

        Caches the evaluated union of active token scopes keyed by DB inode,
        in-process write counter, SQLite ``PRAGMA data_version``, active
        ``endpoint_universe()`` identity, ``named_sets``, and ``min(expires_at)``
        so unauthenticated/invalid requests do an O(1) in-memory check instead
        of scanning SQLite and parsing scopes per row.
        """
        current = time.time() if now is None else float(now)
        named_sets_key = (
            tuple(
                sorted(
                    (k, v.raw if isinstance(v, ScopeExpr) else str(v))
                    for k, v in named_sets.items()
                )
            )
            if named_sets
            else ()
        )
        with self._lock:
            conn = self._open_locked(create=False)
            if conn is None:
                return False
            version_key = self._version_key_locked(conn)
            u_index = _universe_index()
            cached = self._active_scope_cache
            if (
                cached is not None
                and cached.version_key == version_key
                and cached.universe_index is u_index
                and cached.named_sets_key == named_sets_key
                and cached.built_at <= current
                and (
                    cached.next_expires_at is None
                    or current < cached.next_expires_at
                )
            ):
                entry = cached
            else:
                rows = conn.execute(
                    """
                    SELECT t.scope, MIN(t.expires_at) AS min_exp
                    FROM tokens t
                    JOIN accounts a ON a.id = t.account_id
                    WHERE t.revoked_at IS NULL
                      AND a.disabled_at IS NULL
                      AND (t.expires_at IS NULL OR t.expires_at > ?)
                    GROUP BY t.scope
                    """,
                    (current,),
                ).fetchall()
                union_scope = EMPTY
                next_exp: float | None = None
                for row in rows:
                    row_exp = row["min_exp"]
                    if row_exp is not None:
                        f_exp = float(row_exp)
                        if next_exp is None or f_exp < next_exp:
                            next_exp = f_exp
                    parsed = _parse_persisted_scope(
                        str(row["scope"]), named_sets=named_sets,
                    )
                    union_scope = union_scope | parsed
                allowed = union_scope.evaluate(u_index.endpoints)
                entry = _ActiveScopeCache(
                    version_key=version_key,
                    universe_index=u_index,
                    named_sets_key=named_sets_key,
                    built_at=current,
                    next_expires_at=next_exp,
                    allowed_endpoints=allowed,
                    union_scope=union_scope,
                )
                self._active_scope_cache = entry

        if endpoint in entry.allowed_endpoints:
            return True
        if entry.universe_index.exact.get((endpoint.method, endpoint.path)) == endpoint:
            return False
        return entry.union_scope.matches(endpoint)

    def list_active(
        self,
        *,
        owner_id: str | None = None,
        account_id: str | None = None,
        include_all: bool = False,
        now: float | None = None,
        named_sets: Mapping[str, Any] | None = None,
    ) -> list[TokenSpec]:
        """List active non-expired tokens from enabled accounts.

        - ``include_all=True`` (or neither ``owner_id`` nor ``account_id``):
          returns all active DB tokens.
        - ``owner_id``: returns ``owner_id`` (if in DB) and all its transitive
          descendants (including when ``owner_id`` is an env/config/YAML token
          whose children live in ``auth.db``).
        - ``account_id``: filters to active tokens belonging to ``account_id``.
        """
        current = time.time() if now is None else float(now)
        with self._lock:
            conn = self._open_locked(create=False)
            if conn is None:
                return []

            if owner_id is not None and not include_all:
                rows = conn.execute(
                    """
                    WITH RECURSIVE tree(id) AS (
                        SELECT token_id FROM tokens WHERE token_id = ? OR parent_id = ?
                        UNION
                        SELECT t.token_id FROM tokens t JOIN tree tr ON t.parent_id = tr.id
                    )
                    SELECT t.token_id, t.account_id, t.parent_id, t.name, t.scope,
                           t.secret_sha256, t.source, t.created_at, t.expires_at
                    FROM tokens t
                    JOIN accounts a ON a.id = t.account_id
                    WHERE t.token_id IN (SELECT id FROM tree)
                      AND t.revoked_at IS NULL
                      AND a.disabled_at IS NULL
                      AND (t.expires_at IS NULL OR t.expires_at > ?)
                    ORDER BY t.created_at ASC, t.token_id ASC
                    """,
                    (owner_id, owner_id, current),
                ).fetchall()
            elif account_id is not None and not include_all:
                rows = conn.execute(
                    """
                    SELECT t.token_id, t.account_id, t.parent_id, t.name, t.scope,
                           t.secret_sha256, t.source, t.created_at, t.expires_at
                    FROM tokens t
                    JOIN accounts a ON a.id = t.account_id
                    WHERE t.account_id = ?
                      AND t.revoked_at IS NULL
                      AND a.disabled_at IS NULL
                      AND (t.expires_at IS NULL OR t.expires_at > ?)
                    ORDER BY t.created_at ASC, t.token_id ASC
                    """,
                    (account_id, current),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT t.token_id, t.account_id, t.parent_id, t.name, t.scope,
                           t.secret_sha256, t.source, t.created_at, t.expires_at
                    FROM tokens t
                    JOIN accounts a ON a.id = t.account_id
                    WHERE t.revoked_at IS NULL
                      AND a.disabled_at IS NULL
                      AND (t.expires_at IS NULL OR t.expires_at > ?)
                    ORDER BY t.created_at ASC, t.token_id ASC
                    """,
                    (current,),
                ).fetchall()

        return [_hydrate_token(r, named_sets=named_sets) for r in rows]

    def clear(self) -> None:
        """Delete all tokens and non-root accounts (test seam)."""
        with self._lock:
            conn = self._open_locked(create=False)
            if conn is None:
                return
        with self.transaction() as conn:
            conn.execute("DELETE FROM tokens")
            conn.execute("DELETE FROM accounts WHERE id != ?", (ROOT_ACCOUNT_ID,))
