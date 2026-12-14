"""CLI implementation for the ``muse auth`` command group.

Import-light by design: never imports ``fastapi``, ``httpx``, ``torch``, or any
ML library so ``muse auth ...`` works in minimal installs.
"""
from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any, Optional

import typer
import yaml
from typing_extensions import Annotated

from muse.core.auth import (
    Endpoint,
    ScopeExpr,
    ScopeSyntaxError,
    _resolve_tokens_file_path,
    classify_endpoint,
    endpoint_universe,
    generate_token,
    hash_token,
    load_policy,
    parse_scope,
    write_token_entry,
)


def _endpoint_dict(ep: Endpoint, *, partial: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = {
        "method": ep.method,
        "path": ep.path,
        "group": ep.group,
        "modality": ep.modality,
    }
    if partial:
        # The scope names only some paths of this templated route.
        out["partial"] = True
    return out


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
    partial = scope.partial(universe)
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
        "endpoints": [_endpoint_dict(ep, partial=ep in partial) for ep in matched],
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
    if partial:
        typer.echo(
            f"Partial:    {len(partial)} (marked ~: only some paths of the route)"
        )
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
            mark = "~" if ep in partial else " "
            typer.echo(f" {mark}{ep.method:<6} {ep.path}{mod_suffix}")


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
    write: Annotated[
        bool,
        typer.Option("--write", help="Atomically write the hashed token entry to tokens.yaml."),
    ] = False,
    file: Annotated[
        Optional[Path],
        typer.Option(
            "--file",
            help="Explicit tokens.yaml path (defaults to auth.tokens_file or <catalog_dir>/tokens.yaml).",
        ),
    ] = None,
    allow_empty: Annotated[
        bool,
        typer.Option("--allow-empty", help="Allow minting a token matching zero endpoints."),
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Generate a new bearer token and optionally save its SHA-256 hash to tokens.yaml."""
    clean_name = name.strip()
    if not clean_name:
        typer.echo("error: --name must be non-empty", err=True)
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

    raw = generate_token()
    digest = hash_token(raw)

    written_to: str | None = None
    if write:
        target = file.expanduser() if file is not None else _resolve_tokens_file_path()
        try:
            written = write_token_entry(
                target,
                name=clean_name,
                scope=parsed.raw,
                secret_sha256=digest,
            )
        except (ScopeSyntaxError, ValueError, OSError) as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(2)
        written_to = str(written)

    payload = {
        "name": clean_name,
        "scope": parsed.raw,
        "token": raw,
        "sha256": digest,
        "written_to": written_to,
    }

    if as_json:
        typer.echo(json.dumps(payload, indent=2))
        return

    snippet = yaml.safe_dump(
        [{"name": clean_name, "sha256": digest, "scope": parsed.raw}],
        sort_keys=False,
    ).rstrip()
    typer.echo(f"Token (shown once — save it now): {raw}")
    typer.echo(f"Digest: {digest}")
    typer.echo(f"Scope:  {parsed.raw}")
    if written_to is not None:
        typer.echo(f"Written to: {written_to} (mode 0600)")
    typer.echo("")
    typer.echo("YAML entry:")
    typer.echo(snippet)


def _policy_command(
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Display the active authentication policy and configured token metadata."""
    try:
        policy = load_policy()
    except ScopeSyntaxError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2)

    tokens_path = _resolve_tokens_file_path()
    payload = {
        "tokens_file": str(tokens_path),
        "anonymous": policy.anonymous_scope.raw,
        "trusted": policy.trusted_scope.raw,
        "named_sets": {k: v.raw for k, v in sorted(policy.named_sets.items())},
        "tokens": [
            {
                "token_id": spec.token_id,
                "name": spec.name,
                "scope": spec.scope.raw,
                "source": spec.source,
                "created_at": spec.created_at,
                "expires_at": spec.expires_at,
            }
            for spec in policy.tokens
        ],
    }

    if as_json:
        typer.echo(json.dumps(payload, indent=2))
        return

    typer.echo(f"Tokens file: {payload['tokens_file']}")
    typer.echo(f"Anonymous:   {policy.anonymous_scope.raw}")
    typer.echo(f"Trusted:     {policy.trusted_scope.raw}")

    if policy.named_sets:
        typer.echo("Named sets:")
        for set_name, set_scope in sorted(policy.named_sets.items()):
            typer.echo(f"  {set_name}: {set_scope.raw}")

    typer.echo(f"Tokens ({len(policy.tokens)}):")
    if not policy.tokens:
        typer.echo("  (none)")
    else:
        for spec in policy.tokens:
            exp = _fmt_timestamp(spec.expires_at)
            exp_part = f"  expires_at={exp}" if exp else ""
            typer.echo(
                f"  {spec.token_id}  {spec.name}  [{spec.source}]  scope={spec.scope.raw}{exp_part}"
            )


def register_auth_commands(app: typer.Typer) -> typer.Typer:
    """Register ``explain``, ``check``, ``mint``, and ``policy`` onto ``app``."""
    app.command("explain")(_explain_command)
    app.command("check")(_check_command)
    app.command("mint")(_mint_command)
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
