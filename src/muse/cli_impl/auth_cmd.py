"""CLI implementation for the ``muse auth`` command group.

Import-light by design: never imports ``fastapi``, ``httpx``, ``torch``, or any
ML library so ``muse auth ...`` works in minimal installs.
"""
from __future__ import annotations

import datetime
import json
import math
from pathlib import Path
import time
from typing import Any, Optional

import typer
import yaml
from typing_extensions import Annotated

from muse.core.auth import (
    Endpoint,
    ScopeExpr,
    ScopeSyntaxError,
    _resolve_auth_db_path,
    _resolve_tokens_file_path,
    classify_endpoint,
    endpoint_universe,
    generate_token,
    get_auth_db,
    hash_token,
    load_policy,
    parse_scope,
    write_token_entry,
)
from muse.core.auth_db import AuthDBError


def _endpoint_dict(ep: Endpoint) -> dict[str, Any]:
    return {
        "method": ep.method,
        "path": ep.path,
        "group": ep.group,
        "modality": ep.modality,
    }


def _fmt_timestamp(ts: float | None) -> str | None:
    if ts is None:
        return None
    return datetime.datetime.fromtimestamp(ts, tz=datetime.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def _load_named_sets_for_file(file_path: Path | None) -> dict[str, Any]:
    """Load named sets from an explicit tokens file (if given) or active policy."""
    if file_path is None:
        return dict(load_policy().named_sets)

    target = file_path.expanduser()
    if not target.exists():
        return {}
    loaded = yaml.safe_load(target.read_text(encoding="utf-8"))
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ScopeSyntaxError(f"tokens file {target} must be a YAML mapping")
    raw_sets = loaded.get("sets")
    if raw_sets is None:
        return {}
    if not isinstance(raw_sets, dict):
        raise ScopeSyntaxError(f"'sets' in {target} must be a mapping")
    return dict(raw_sets)


def _explain_command(
    expr: Annotated[str, typer.Argument(help="Scope expression to parse and evaluate.")],
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Parse a scope expression and list the endpoints it grants."""
    try:
        policy = load_policy()
        scope = parse_scope(expr, named_sets=policy.named_sets)
    except ScopeSyntaxError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2)

    universe = endpoint_universe()
    reachable = scope.evaluate(universe)
    matched = [ep for ep in universe if ep in reachable]
    groups = sorted({ep.group for ep in matched})
    modalities = sorted({ep.modality for ep in matched if ep.modality is not None})
    is_empty = len(matched) == 0
    is_universal = scope.is_universal(universe)

    payload = {
        "expression": expr,
        "canonical": scope.raw,
        "empty": is_empty,
        "universal": is_universal,
        "count": len(matched),
        "groups": groups,
        "modalities": modalities,
        "endpoints": [_endpoint_dict(ep) for ep in matched],
    }

    if as_json:
        typer.echo(json.dumps(payload, indent=2))
        return

    qualifier = ""
    if is_universal:
        qualifier = " (universal)"
    elif is_empty:
        qualifier = " (empty)"
    typer.echo(f"Expression: {expr}")
    typer.echo(f"Canonical:  {scope.raw}")
    typer.echo(f"Endpoints:  {len(matched)} / {len(universe)}{qualifier}")
    if groups:
        typer.echo(f"Groups:     {', '.join(groups)}")
    if modalities:
        typer.echo(f"Modalities: {', '.join(modalities)}")

    if not matched:
        return

    by_group: dict[str, list[Endpoint]] = {}
    for ep in matched:
        by_group.setdefault(ep.group, []).append(ep)

    for group in groups:
        eps = by_group[group]
        typer.echo("")
        typer.echo(f"[{group}] ({len(eps)})")
        for ep in eps:
            mod_suffix = f"  [{ep.modality}]" if ep.modality else ""
            typer.echo(f"  {ep.method:<6} {ep.path}{mod_suffix}")


def _check_command(
    expr: Annotated[str, typer.Argument(help="Scope expression to evaluate.")],
    method: Annotated[str, typer.Argument(help="HTTP method (e.g. GET, POST).")],
    path: Annotated[str, typer.Argument(help="HTTP path (e.g. /v1/audio/speech).")],
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Check whether a scope expression allows METHOD PATH."""
    try:
        policy = load_policy()
        scope = parse_scope(expr, named_sets=policy.named_sets)
    except ScopeSyntaxError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2)

    ep = classify_endpoint(method, path)
    allowed = scope.matches(ep)

    payload = {
        "allowed": allowed,
        "expression": expr,
        "canonical": scope.raw,
        "endpoint": _endpoint_dict(ep),
    }

    if as_json:
        typer.echo(json.dumps(payload, indent=2))
    else:
        verdict = "ALLOWED" if allowed else "DENIED"
        extra = f"group={ep.group}"
        if ep.modality:
            extra += f" modality={ep.modality}"
        typer.echo(f"{verdict}  {ep.method} {ep.path}  ({extra})")

    if not allowed:
        raise typer.Exit(1)


def _mint_command(
    name: Annotated[str, typer.Option("--name", help="Human-readable name for the token.")],
    scope: Annotated[str, typer.Option("--scope", help="Scope expression granted to the token.")],
    account: Annotated[
        Optional[str],
        typer.Option("--account", help="Account ID that owns the token (defaults to token ID)."),
    ] = None,
    ttl: Annotated[
        Optional[float],
        typer.Option("--ttl", help="Optional token lifetime in seconds."),
    ] = None,
    write: Annotated[
        bool,
        typer.Option("--write", help="Persist the hashed token to auth.db (or --file tokens.yaml)."),
    ] = False,
    db: Annotated[
        Optional[Path],
        typer.Option(
            "--db",
            help="Explicit auth.db path (defaults to auth.db_path or <catalog_dir>/auth.db).",
        ),
    ] = None,
    file: Annotated[
        Optional[Path],
        typer.Option(
            "--file",
            help="Explicit tokens.yaml path (writes YAML instead of auth.db when set).",
        ),
    ] = None,
    allow_empty: Annotated[
        bool,
        typer.Option("--allow-empty", help="Allow minting a token matching zero endpoints."),
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Generate a new bearer token and optionally save its SHA-256 hash to auth.db."""
    clean_name = name.strip()
    if not clean_name:
        typer.echo("error: --name must be non-empty", err=True)
        raise typer.Exit(2)

    if ttl is not None and (not math.isfinite(ttl) or ttl <= 0):
        typer.echo("error: --ttl must be positive and finite", err=True)
        raise typer.Exit(2)

    try:
        named_sets = _load_named_sets_for_file(file)
        parsed: ScopeExpr = parse_scope(scope, named_sets=named_sets)
    except ScopeSyntaxError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2)

    universe = endpoint_universe()
    if parsed.is_empty(universe) and not allow_empty:
        typer.echo(
            f"error: scope {scope!r} matches 0 endpoints (pass --allow-empty to override)",
            err=True,
        )
        raise typer.Exit(2)

    expires_at = (time.time() + float(ttl)) if ttl is not None else None
    token_id: str | None = None
    account_id: str | None = account.strip() if account and account.strip() else None
    written_to: str | None = None

    if write and file is not None:
        raw = generate_token()
        digest = hash_token(raw)
        target = file.expanduser()
        try:
            written = write_token_entry(
                target,
                name=clean_name,
                scope=parsed.raw,
                secret_sha256=digest,
                account_id=account_id,
                expires_at=expires_at,
            )
        except (ScopeSyntaxError, ValueError, OSError) as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(2)
        written_to = str(written)
    elif write:
        target_db = db.expanduser() if db is not None else _resolve_auth_db_path()
        try:
            auth_db = get_auth_db(db_path=target_db, create=True)
            issued_raw, spec = auth_db.issue_token(
                name=clean_name,
                scope=parsed,
                account_id=account_id,
                expires_at=expires_at,
                named_sets=named_sets,
            )
        except (AuthDBError, ScopeSyntaxError, ValueError, OSError) as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(2)
        assert issued_raw is not None
        raw = issued_raw
        digest = spec.secret_sha256
        token_id = spec.token_id
        account_id = spec.account_id
        written_to = str(target_db)
    else:
        raw = generate_token()
        digest = hash_token(raw)

    payload = {
        "token_id": token_id,
        "account_id": account_id,
        "name": clean_name,
        "scope": parsed.raw,
        "token": raw,
        "sha256": digest,
        "expires_at": expires_at,
        "written_to": written_to,
    }

    if as_json:
        typer.echo(json.dumps(payload, indent=2))
        return

    typer.echo(f"Token (shown once — save it now): {raw}")
    if token_id is not None:
        typer.echo(f"Token ID:   {token_id}")
    if account_id is not None:
        typer.echo(f"Account ID: {account_id}")
    typer.echo(f"Digest: {digest}")
    typer.echo(f"Scope:  {parsed.raw}")
    if written_to is not None:
        typer.echo(f"Written to: {written_to} (mode 0600)")
    else:
        typer.echo(
            "Note: token was NOT persisted (pass --write to save to auth.db, "
            "or --write --file <path> to save to tokens.yaml)."
        )
        if file is not None:
            entry: dict[str, Any] = {
                "name": clean_name,
                "sha256": digest,
                "scope": parsed.raw,
            }
            if account_id is not None:
                entry["account_id"] = account_id
            if expires_at is not None:
                entry["expires_at"] = _fmt_timestamp(expires_at)
            snippet = yaml.safe_dump([entry], sort_keys=False).rstrip()
            typer.echo("")
            typer.echo("YAML entry:")
            typer.echo(snippet)


def _list_command(
    account: Annotated[
        Optional[str],
        typer.Option("--account", help="Filter tokens to a single account ID."),
    ] = None,
    db: Annotated[
        Optional[Path],
        typer.Option(
            "--db",
            help="Explicit auth.db path (defaults to auth.db_path or <catalog_dir>/auth.db).",
        ),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """List active static and auth.db tokens (never secrets or hashes)."""
    try:
        explicit_db = get_auth_db(db_path=db.expanduser()) if db is not None else None
        policy = load_policy(auth_db=explicit_db)
        specs = [s for s in policy.tokens if not s.is_expired()]
        if account:
            specs = [s for s in specs if s.account_id == account]
            db_specs = policy.auth_db.list_active(
                account_id=account, named_sets=policy.named_sets,
            )
        else:
            db_specs = policy.auth_db.list_active(
                include_all=True, named_sets=policy.named_sets,
            )
    except (AuthDBError, ScopeSyntaxError, OSError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2)

    seen = {s.token_id for s in specs}
    for spec in db_specs:
        if spec.token_id not in seen:
            seen.add(spec.token_id)
            specs.append(spec)

    rows = [
        {
            "token_id": spec.token_id,
            "account_id": spec.account_id,
            "name": spec.name,
            "scope": spec.scope.raw,
            "source": spec.source,
            "parent_id": spec.parent_id,
            "created_at": spec.created_at,
            "expires_at": spec.expires_at,
        }
        for spec in specs
    ]

    if as_json:
        typer.echo(json.dumps({"tokens": rows}, indent=2))
        return

    typer.echo(f"Tokens ({len(rows)}):")
    if not rows:
        typer.echo("  (none)")
        return
    for row in rows:
        exp = _fmt_timestamp(row["expires_at"])
        exp_part = f"  expires_at={exp}" if exp else ""
        typer.echo(
            f"  {row['token_id']}  account={row['account_id']}  {row['name']}  "
            f"[{row['source']}]  scope={row['scope']}{exp_part}"
        )


def _revoke_command(
    token_id: Annotated[str, typer.Argument(help="Token ID in auth.db to cascade-revoke.")],
    db: Annotated[
        Optional[Path],
        typer.Option(
            "--db",
            help="Explicit auth.db path (defaults to auth.db_path or <catalog_dir>/auth.db).",
        ),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Revoke a token in auth.db and all derived descendants atomically."""
    try:
        auth_db = get_auth_db(db_path=db.expanduser()) if db is not None else get_auth_db()
        revoked_ids = auth_db.revoke(token_id)
    except (AuthDBError, OSError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2)
    if not revoked_ids:
        typer.echo(f"error: active token {token_id!r} not found in auth.db", err=True)
        raise typer.Exit(1)

    payload = {
        "token_id": token_id,
        "revoked_ids": revoked_ids,
        "revoked": True,
    }
    if as_json:
        typer.echo(json.dumps(payload, indent=2))
        return
    typer.echo(f"Revoked {len(revoked_ids)} token(s): {', '.join(revoked_ids)}")


def _accounts_command(
    db: Annotated[
        Optional[Path],
        typer.Option(
            "--db",
            help="Explicit auth.db path (defaults to auth.db_path or <catalog_dir>/auth.db).",
        ),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """List accounts stored in auth.db."""
    try:
        auth_db = get_auth_db(db_path=db.expanduser()) if db is not None else get_auth_db()
        accounts = auth_db.list_accounts()
    except (AuthDBError, OSError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2)
    if as_json:
        typer.echo(json.dumps({"accounts": accounts}, indent=2))
        return

    typer.echo(f"Accounts ({len(accounts)}):")
    if not accounts:
        typer.echo("  (none)")
        return
    for acct in accounts:
        status = "disabled" if acct["disabled_at"] is not None else "active"
        typer.echo(
            f"  {acct['id']}  name={acct['name']}  status={status}  "
            f"active_tokens={acct['active_tokens']}"
        )


def _disable_account_command(
    account_id: Annotated[str, typer.Argument(help="Account ID to disable in auth.db.")],
    db: Annotated[
        Optional[Path],
        typer.Option(
            "--db",
            help="Explicit auth.db path (defaults to auth.db_path or <catalog_dir>/auth.db).",
        ),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Disable an account and cascade-revoke every active token belonging to it."""
    try:
        auth_db = get_auth_db(db_path=db.expanduser()) if db is not None else get_auth_db()
        if auth_db.get_account(account_id) is None:
            typer.echo(f"error: account {account_id!r} not found in auth.db", err=True)
            raise typer.Exit(1)
        revoked_ids = auth_db.disable_account(account_id)
    except (AuthDBError, OSError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2)

    payload = {
        "account_id": account_id,
        "disabled": True,
        "revoked_ids": revoked_ids,
    }
    if as_json:
        typer.echo(json.dumps(payload, indent=2))
        return
    typer.echo(
        f"Disabled account {account_id!r} (revoked {len(revoked_ids)} active token(s))"
    )


def _policy_command(
    db: Annotated[
        Optional[Path],
        typer.Option(
            "--db",
            help="Explicit auth.db path (defaults to auth.db_path or <catalog_dir>/auth.db).",
        ),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Display the active authentication policy and configured token metadata."""
    auth_db_path = db.expanduser() if db is not None else _resolve_auth_db_path()
    try:
        explicit_db = get_auth_db(db_path=auth_db_path) if db is not None else None
        policy = load_policy(auth_db=explicit_db)
        db_specs = policy.auth_db.list_active(
            include_all=True, named_sets=policy.named_sets,
        )
    except (AuthDBError, ScopeSyntaxError, OSError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2)

    tokens_path = _resolve_tokens_file_path()
    all_specs = list(policy.tokens)
    seen_ids = {s.token_id for s in all_specs}
    for spec in db_specs:
        if spec.token_id not in seen_ids:
            seen_ids.add(spec.token_id)
            all_specs.append(spec)

    payload = {
        "auth_db": str(auth_db_path),
        "tokens_file": str(tokens_path),
        "anonymous": policy.anonymous_scope.raw,
        "named_sets": {k: v.raw for k, v in sorted(policy.named_sets.items())},
        "tokens": [
            {
                "token_id": spec.token_id,
                "account_id": spec.account_id,
                "name": spec.name,
                "scope": spec.scope.raw,
                "source": spec.source,
                "parent_id": spec.parent_id,
                "created_at": spec.created_at,
                "expires_at": spec.expires_at,
            }
            for spec in all_specs
        ],
    }

    if as_json:
        typer.echo(json.dumps(payload, indent=2))
        return

    typer.echo(f"Auth DB:     {payload['auth_db']}")
    typer.echo(f"Tokens file: {payload['tokens_file']}")
    typer.echo(f"Anonymous:   {policy.anonymous_scope.raw}")

    if policy.named_sets:
        typer.echo("Named sets:")
        for set_name, set_scope in sorted(policy.named_sets.items()):
            typer.echo(f"  {set_name}: {set_scope.raw}")

    typer.echo(f"Tokens ({len(all_specs)}):")
    if not all_specs:
        typer.echo("  (none)")
    else:
        for spec in all_specs:
            exp = _fmt_timestamp(spec.expires_at)
            exp_part = f"  expires_at={exp}" if exp else ""
            typer.echo(
                f"  {spec.token_id}  account={spec.account_id}  {spec.name}  "
                f"[{spec.source}]  scope={spec.scope.raw}{exp_part}"
            )


def register_auth_commands(app: typer.Typer) -> typer.Typer:
    """Register auth subcommands onto ``app``."""
    app.command("explain")(_explain_command)
    app.command("check")(_check_command)
    app.command("mint")(_mint_command)
    app.command("list")(_list_command)
    app.command("revoke")(_revoke_command)
    app.command("accounts")(_accounts_command)
    app.command("disable-account")(_disable_account_command)
    app.command("policy")(_policy_command)
    return app


def build_auth_app() -> typer.Typer:
    """Create a standalone ``muse auth`` Typer sub-application."""
    sub = typer.Typer(
        name="auth",
        help="inspect and manage bearer token scopes and policy",
        no_args_is_help=True,
        rich_markup_mode="rich",
        context_settings={"help_option_names": ["-h", "--help"]},
    )
    return register_auth_commands(sub)
