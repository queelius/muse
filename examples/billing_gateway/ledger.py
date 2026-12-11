"""SQLite WAL ledger for expiring, budgeted API keys and metered Muse usage.

All monetary amounts are stored as integer microcents (``1 USD = 1_000_000``
microcents, so ``$0.0001 = 100``) to avoid floating-point rounding drift.
Raw API keys (``sk-muse-...``) are returned ONCE on creation; only their
SHA-256 digest is persisted.
"""
from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MICROCENTS_PER_USD = 1_000_000


def usd_to_microcents(usd: float) -> int:
    return round(float(usd) * MICROCENTS_PER_USD)


def microcents_to_usd(mc: int) -> float:
    return round(int(mc) / MICROCENTS_PER_USD, 6)


def _hash_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ApiKeyRecord:
    key_id: str
    name: str
    key_prefix: str
    balance_microcents: int
    spent_microcents: int
    expires_at: float | None
    allowed_modalities: list[str] | None
    rate_limit_rpm: int
    revoked: bool
    created_at: float

    def to_public_dict(self) -> dict[str, Any]:
        now = time.time()
        expired = self.expires_at is not None and now >= self.expires_at
        return {
            "key_id": self.key_id,
            "name": self.name,
            "key_prefix": self.key_prefix,
            "balance_usd": microcents_to_usd(self.balance_microcents),
            "spent_usd": microcents_to_usd(self.spent_microcents),
            "expires_at": self.expires_at,
            "expired": expired,
            "allowed_modalities": self.allowed_modalities,
            "rate_limit_rpm": self.rate_limit_rpm,
            "revoked": self.revoked,
            "active": (not self.revoked) and (not expired) and self.balance_microcents > 0,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class Reservation:
    id: str
    credit: int


class AdmissionDenied(Exception):
    def __init__(self, status: int, code: str):
        super().__init__(code.replace("_", " "))
        self.status = status
        self.code = code


class GatewayLedger:
    """Thread-safe SQLite WAL store for API keys and metered usage."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path).expanduser()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS api_keys (
                    key_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    key_prefix TEXT NOT NULL,
                    key_hash TEXT NOT NULL UNIQUE,
                    balance_microcents INTEGER NOT NULL,
                    spent_microcents INTEGER NOT NULL DEFAULT 0,
                    expires_at REAL,
                    allowed_modalities TEXT,
                    rate_limit_rpm INTEGER NOT NULL DEFAULT 60,
                    revoked INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS usage_ledger (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    key_id TEXT NOT NULL,
                    request_id TEXT,
                    path TEXT NOT NULL,
                    modality TEXT NOT NULL,
                    model TEXT NOT NULL,
                    status_code INTEGER NOT NULL,
                    forward_ms REAL NOT NULL,
                    load_ms REAL NOT NULL DEFAULT 0.0,
                    cold INTEGER NOT NULL DEFAULT 0,
                    cost_microcents INTEGER NOT NULL,
                    balance_after_microcents INTEGER NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS reservations (
                    id TEXT PRIMARY KEY,
                    key_id TEXT NOT NULL,
                    credit INTEGER NOT NULL,
                    admitted REAL NOT NULL,
                    expires REAL NOT NULL,
                    charged INTEGER,
                    balance_after INTEGER
                );
                CREATE INDEX IF NOT EXISTS idx_hold_key ON reservations(key_id, admitted);
                CREATE INDEX IF NOT EXISTS idx_pending_key ON reservations(key_id, expires) WHERE charged IS NULL;
                CREATE INDEX IF NOT EXISTS idx_usage_key_ts ON usage_ledger(key_id, created_at DESC);
                """
            )
            self._conn.commit()

    @contextmanager
    def _write(self):
        with self._lock, self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            yield

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> ApiKeyRecord:
        mods_raw = row["allowed_modalities"]
        mods = json.loads(mods_raw) if mods_raw else None
        return ApiKeyRecord(
            key_id=str(row["key_id"]),
            name=str(row["name"]),
            key_prefix=str(row["key_prefix"]),
            balance_microcents=int(row["balance_microcents"]),
            spent_microcents=int(row["spent_microcents"]),
            expires_at=float(row["expires_at"]) if row["expires_at"] is not None else None,
            allowed_modalities=mods,
            rate_limit_rpm=int(row["rate_limit_rpm"]),
            revoked=bool(row["revoked"]),
            created_at=float(row["created_at"]),
        )

    def create_key(
        self,
        *,
        name: str,
        budget_usd: float,
        expires_at: float | None = None,
        allowed_modalities: list[str] | None = None,
        rate_limit_rpm: int = 60,
    ) -> tuple[ApiKeyRecord, str]:
        if budget_usd < 0:
            raise ValueError("budget_usd must be >= 0")
        raw_key = f"sk-muse-{secrets.token_hex(24)}"
        key_id = f"key_{secrets.token_hex(6)}"
        prefix = raw_key[:14] + "..."
        now = time.time()
        bal = usd_to_microcents(budget_usd)
        mods_json = json.dumps(list(allowed_modalities)) if allowed_modalities is not None else None
        with self._write():
            self._conn.execute(
                """
                INSERT INTO api_keys (
                    key_id, name, key_prefix, key_hash, balance_microcents,
                    spent_microcents, expires_at, allowed_modalities,
                    rate_limit_rpm, revoked, created_at
                ) VALUES (?, ?, ?, ?, ?, 0, ?, ?, ?, 0, ?)
                """,
                (
                    key_id,
                    name.strip() or "unnamed",
                    prefix,
                    _hash_key(raw_key),
                    bal,
                    expires_at,
                    mods_json,
                    max(1, int(rate_limit_rpm)),
                    now,
                ),
            )
            row = self._conn.execute(
                "SELECT * FROM api_keys WHERE key_id = ?", (key_id,),
            ).fetchone()
        assert row is not None
        return self._row_to_record(row), raw_key

    def authenticate(self, raw_key: str) -> ApiKeyRecord | None:
        digest = _hash_key(raw_key)
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM api_keys WHERE key_hash = ?", (digest,),
            ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def get_key(self, key_id: str) -> ApiKeyRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM api_keys WHERE key_id = ?", (key_id,),
            ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def list_keys(self) -> list[ApiKeyRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM api_keys ORDER BY created_at DESC",
            ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def topup(self, key_id: str, amount_usd: float) -> ApiKeyRecord:
        if amount_usd <= 0:
            raise ValueError("amount_usd must be > 0")
        delta = usd_to_microcents(amount_usd)
        with self._write():
            cur = self._conn.execute(
                "UPDATE api_keys SET balance_microcents = balance_microcents + ? WHERE key_id = ?",
                (delta, key_id),
            )
            if cur.rowcount == 0:
                raise KeyError(f"unknown key_id {key_id!r}")
            row = self._conn.execute(
                "SELECT * FROM api_keys WHERE key_id = ?", (key_id,),
            ).fetchone()
        assert row is not None
        return self._row_to_record(row)

    def revoke(self, key_id: str) -> ApiKeyRecord:
        with self._write():
            cur = self._conn.execute(
                "UPDATE api_keys SET revoked = 1 WHERE key_id = ?", (key_id,),
            )
            if cur.rowcount == 0:
                raise KeyError(f"unknown key_id {key_id!r}")
            row = self._conn.execute(
                "SELECT * FROM api_keys WHERE key_id = ?", (key_id,),
            ).fetchone()
        assert row is not None
        return self._row_to_record(row)

    def reserve(self, key_id: str, *, minimum: int, maximum: int, lifetime: float) -> Reservation:
        """Serialize authorization, RPM and prepaid admission across gateway processes."""
        with self._write():
            now = time.time()
            row = self._conn.execute("SELECT * FROM api_keys WHERE key_id=?", (key_id,)).fetchone()
            if row is None or row["revoked"]:
                raise AdmissionDenied(401, "key_revoked")
            if row["expires_at"] is not None and row["expires_at"] <= now:
                raise AdmissionDenied(401, "key_expired")
            recent = self._conn.execute(
                "SELECT COUNT(*) FROM reservations WHERE key_id=? AND admitted>?",
                (key_id, now - 60),
            ).fetchone()[0]
            if recent >= row["rate_limit_rpm"]:
                raise AdmissionDenied(429, "rate_limit_exceeded")
            held = self._conn.execute(
                "SELECT COALESCE(SUM(credit),0) FROM reservations "
                "WHERE key_id=? AND charged IS NULL AND expires>?",
                (key_id, now),
            ).fetchone()[0]
            credit = min(maximum, row["balance_microcents"] - held)
            if credit < minimum:
                raise AdmissionDenied(402, "insufficient_balance")
            reservation = Reservation(secrets.token_hex(16), credit)
            self._conn.execute(
                "INSERT INTO reservations(id,key_id,credit,admitted,expires) VALUES (?,?,?,?,?)",
                (reservation.id, key_id, credit, now, now + lifetime),
            )
            return reservation

    def settle(
        self,
        reservation: Reservation,
        *,
        request_id: str | None,
        path: str,
        modality: str,
        model: str,
        status_code: int,
        forward_ms: float,
        load_ms: float,
        cold: bool,
        cost_microcents: int,
    ) -> tuple[int, int]:
        """Charge once, release unused credit and record usage in the same transaction."""
        with self._write():
            now = time.time()
            row = self._conn.execute(
                "SELECT * FROM reservations WHERE id=?", (reservation.id,)
            ).fetchone()
            if row is None:
                raise KeyError("unknown reservation")
            if row["charged"] is not None:
                return row["charged"], row["balance_after"]
            # Expired holds have already become available to new admissions.
            charge = min(row["credit"], max(0, cost_microcents)) if now < row["expires"] else 0
            key_id = row["key_id"]
            self._conn.execute(
                "UPDATE api_keys SET balance_microcents=balance_microcents-?, "
                "spent_microcents=spent_microcents+? WHERE key_id=?",
                (charge, charge, key_id),
            )
            balance = self._conn.execute(
                "SELECT balance_microcents FROM api_keys WHERE key_id=?",
                (key_id,),
            ).fetchone()[0]
            self._conn.execute(
                "INSERT INTO usage_ledger (key_id,request_id,path,modality,model,status_code,"
                "forward_ms,load_ms,cold,cost_microcents,balance_after_microcents,created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    key_id,
                    request_id,
                    path,
                    modality,
                    model,
                    status_code,
                    forward_ms,
                    load_ms,
                    int(cold),
                    charge,
                    balance,
                    now,
                ),
            )
            self._conn.execute(
                "UPDATE reservations SET charged=?,balance_after=? WHERE id=?",
                (charge, balance, reservation.id),
            )
            return charge, balance

    def recent_usage(
        self, *, key_id: str | None = None, limit: int = 50,
    ) -> list[dict[str, Any]]:
        lim = max(1, min(int(limit), 500))
        with self._lock:
            if key_id is not None:
                rows = self._conn.execute(
                    "SELECT * FROM usage_ledger WHERE key_id = ? ORDER BY id DESC LIMIT ?",
                    (key_id, lim),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM usage_ledger ORDER BY id DESC LIMIT ?",
                    (lim,),
                ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "key_id": r["key_id"],
                "request_id": r["request_id"],
                "path": r["path"],
                "modality": r["modality"],
                "model": r["model"],
                "status_code": int(r["status_code"]),
                "forward_ms": round(float(r["forward_ms"]), 1),
                "load_ms": round(float(r["load_ms"]), 1),
                "cold": bool(r["cold"]),
                "cost_usd": microcents_to_usd(int(r["cost_microcents"])),
                "balance_after_usd": microcents_to_usd(int(r["balance_after_microcents"])),
                "created_at": float(r["created_at"]),
            }
            for r in rows
        ]
