"""`muse` CLI.

Hand-written, local commands: `serve` (start the server), `mcp` (the MCP
bridge), `auth` (local token tools) and the hidden `_worker` /
`_probe_worker` subprocess entry points. Every other command is generated
from the operation table (`muse.cli_impl.http_projection`) and is a client
of a running `muse serve`: it sends one HTTP request to `MUSE_SERVER`
(default http://localhost:6873) with `MUSE_TOKEN` as the bearer.

Generation endpoints are plain HTTP (curl, the OpenAI SDK, or `muse mcp`).
Heavy imports (torch, diffusers) are kept out of this module so
`muse --help` stays instant.
"""
from __future__ import annotations

import logging
from enum import Enum
from typing import Optional

import typer
from typing_extensions import Annotated


log = logging.getLogger("muse")


class LogLevel(str, Enum):
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


class Device(str, Enum):
    auto = "auto"
    cpu = "cpu"
    cuda = "cuda"
    mps = "mps"


class McpFilter(str, Enum):
    all = "all"
    admin = "admin"
    inference = "inference"


# Top-level Typer app. rich_markup_mode lets help strings use [bold]
# and similar inline rich tags; we don't lean on it heavily but it
# costs nothing.
_TYPER_SETTINGS = {
    "no_args_is_help": True,
    "rich_markup_mode": "rich",
    "context_settings": {"help_option_names": ["-h", "--help"]},
}
app = typer.Typer(
    name="muse",
    help="Multi-modality generation server + admin CLI",
    **_TYPER_SETTINGS,
)


def _subapp(name: str, help: str) -> typer.Typer:
    """Create a command group with the top-level app's shared settings."""
    sub = typer.Typer(name=name, help=help, **_TYPER_SETTINGS)
    app.add_typer(sub, name=name)
    return sub


_GROUPS = {
    "models": "manage the model catalog",
    "weights": "inspect, verify, and manifest weights across local filesystem roots",
    "config": "inspect and edit the server's config.yaml",
    "doctor": "diagnose the server's storage and owned runtime resources",
    "storage": "inspect and reclaim Muse-owned disk space",
    "telemetry": "view, export, and manage request traces and resource metrics",
    "workers": "control the server's worker processes",
    "jobs": "follow long-running admin jobs",
}
_group_apps = {name: _subapp(name, help) for name, help in _GROUPS.items()}
auth_app = _subapp(
    "auth", "inspect, test, and mint scoped Bearer tokens",
)
from muse.cli_impl.auth_cmd import register_auth_commands as _register_auth_commands

_register_auth_commands(auth_app)


def _version_callback(value: bool) -> bool:
    """Print the installed distribution version for eager version flags."""
    if value:
        from muse import __version__

        typer.echo(__version__)
        raise typer.Exit()
    return value


def _strip_access_query(record: logging.LogRecord) -> bool:
    """Drop the query string from an access-log line (it may hold a log-stream ticket)."""
    if record.name == "uvicorn.access" and isinstance(record.args, tuple) and len(record.args) == 5:
        client, method, path, version, status = record.args
        record.args = (client, method, str(path).partition("?")[0], version, status)
    return True


def _dev_console(record: logging.LogRecord) -> bool:
    """Keep gateway diagnostics, omitting wire chatter and query-string tickets."""
    _strip_access_query(record)
    return record.levelno >= logging.WARNING or record.name.startswith(("muse", "uvicorn"))


@app.callback()
def _root(
    ctx: typer.Context,
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            callback=_version_callback,
            is_eager=True,
            help="show the installed muse version and exit",
        ),
    ] = False,
    log_level: Annotated[
        LogLevel,
        typer.Option("--log-level", help="root logger verbosity"),
    ] = LogLevel.INFO,
) -> None:
    """Root callback: configure logging before any subcommand runs."""
    if ctx.invoked_subcommand == "serve" and log_level == LogLevel.DEBUG:
        console = logging.StreamHandler()
        console.addFilter(_dev_console)
        logging.basicConfig(
            level=logging.DEBUG, handlers=[console], datefmt="%H:%M:%S",
            format="%(asctime)s %(levelname)s %(name)s %(message)s",
        )
    else:
        logging.basicConfig(level=getattr(logging, log_level.value), format="%(message)s")
    if ctx.invoked_subcommand == "serve":
        # At every log level, not only DEBUG.
        logging.getLogger("uvicorn.access").addFilter(_strip_access_query)


# Generated client commands ---------------------------------------------------

from muse.cli_impl.http_projection import install_projected_cli as _install_projected_cli

_install_projected_cli(app, _group_apps)


def _resolve_serve_device(cli_device: "Device | None") -> str:
    """Resolve the effective `muse serve` device.

    Precedence: explicit `--device` flag > `server.device` config
    (MUSE_DEVICE env / config.yaml) > registry default ("auto").
    `cli_device` is None when the flag was not passed, which is what
    lets the config/env value take over; an explicit flag always wins
    since it is passed as `override`.
    """
    from muse.core import config
    override = cli_device.value if cli_device is not None else None
    return config.get("server.device", override=override)


def _warn_if_no_auth_configured() -> None:
    """Warn at `muse serve` startup when closed-by-default auth has zero tokens."""
    from muse.core import auth

    try:
        policy = auth.load_policy()
    except Exception:  # noqa: BLE001
        return
    if not policy.anonymous_scope.is_empty():
        return
    try:
        if policy.active_static_tokens():
            return
        has_db_tokens = bool(
            policy.auth_db.list_active(
                include_all=True, named_sets=policy.named_sets,
            )
        )
    except Exception:  # noqa: BLE001
        return
    if not has_db_tokens:
        log.warning(
            "Starting with no configured tokens (auth.token / auth.db / "
            "tokens.yaml) and auth.anonymous_scope=none: all protected "
            "endpoints will return 503 until you set MUSE_TOKEN (or "
            "auth.token), mint a token with `muse auth mint --write`, or "
            "configure MUSE_ANONYMOUS_SCOPE."
        )


def _is_loopback_host(host: str) -> bool:
    """Return True if ``host`` names a loopback interface (localhost, 127.0.0.0/8, ::1)."""
    import ipaddress

    cleaned = host.strip().lower()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    if cleaned == "localhost" or cleaned.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def _warn_dev_mode(bind_host: str, bind_port: int) -> None:
    """Log a prominent startup warning banner when ``--dev`` disables auth."""
    if _is_loopback_host(bind_host):
        log.warning(
            "\n"
            "========================================================================\n"
            "  WARNING: --dev mode enabled (auth.anonymous_scope=*)\n"
            "  Authentication is DISABLED for this server process. Any local caller\n"
            "  can access discovery, telemetry, inference, and admin endpoints on\n"
            "  %s:%s without a token. Do NOT use --dev in production.\n"
            "========================================================================",
            bind_host,
            bind_port,
        )
    else:
        log.warning(
            "\n"
            "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n"
            "  DANGER: --dev mode enabled on NON-LOOPBACK host %s:%s!\n"
            "  Authentication is DISABLED (auth.anonymous_scope=*). ANYONE who can\n"
            "  reach %s:%s over the network has FULL UNRESTRICTED access to\n"
            "  discovery, telemetry, inference, and admin endpoints (including\n"
            "  pulling models and changing config) without a token!\n"
            "  Bind to 127.0.0.1 or configure MUSE_TOKEN instead.\n"
            "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!",
            bind_host,
            bind_port,
            bind_host,
            bind_port,
        )


@app.command("serve")
def serve(
    host: Annotated[Optional[str], typer.Option(
        help="Bind address ($MUSE_HOST or server.host, default 127.0.0.1)",
    )] = None,
    port: Annotated[Optional[int], typer.Option(
        min=1, max=65535, help="Bind port ($MUSE_PORT or server.port, default 6873)",
    )] = None,
    device: Annotated[
        Optional[Device],
        typer.Option(
            help="default device for models (auto|cpu|cuda|mps); "
            "default: $MUSE_DEVICE or config server.device, else auto",
        ),
    ] = None,
    dev: Annotated[
        bool,
        typer.Option(
            "--dev",
            help="Development mode: disable authentication for this process "
            "(sets auth.anonymous_scope=* without modifying config.yaml). "
            "Do NOT use on untrusted networks.",
        ),
    ] = False,
) -> None:
    """Start the HTTP gateway and load models into workers on demand."""
    import contextlib
    from muse.cli_impl.serve import run_serve
    from muse.core import config
    try:
        cfg = config.validated_config()
        bind_host = cfg.get("server.host", override=host)
        bind_port = cfg.get("server.port", override=port)
        effective_device = _resolve_serve_device(device)
    except config.ConfigError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2) from exc

    dev_ctx = (
        config.process_override("auth.anonymous_scope", "*")
        if dev
        else contextlib.nullcontext()
    )
    with dev_ctx:
        if dev:
            _warn_dev_mode(bind_host, bind_port)
        else:
            _warn_if_no_auth_configured()
        try:
            rc = run_serve(
                host=bind_host,
                port=bind_port,
                device=effective_device,
            )
        except config.ConfigError as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(2) from exc
    raise typer.Exit(rc or 0)


@app.command("mcp")
def mcp(
    http: Annotated[
        bool,
        typer.Option(
            "--http/--stdio",
            help="Streamable HTTP mode instead of stdio (default: stdio for desktop apps)",
        ),
    ] = False,
    port: Annotated[
        int, typer.Option(help="port for Streamable HTTP mode"),
    ] = 8088,
    server: Annotated[
        Optional[str],
        typer.Option(help="muse server URL (default: $MUSE_SERVER or http://localhost:6873)"),
    ] = None,
    token: Annotated[
        Optional[str],
        typer.Option(
            "--token",
            help="bearer token for muse server and MCP HTTP transport (default: $MUSE_TOKEN)",
        ),
    ] = None,
    filter_kind: Annotated[
        McpFilter,
        typer.Option(
            "--filter",
            help="restrict tool surface (default: all)",
        ),
    ] = McpFilter.all,
) -> None:
    """Run an MCP server bridging muse to LLM clients (Claude Desktop, Cursor)."""
    from muse.cli_impl.mcp_server import run_mcp_server
    from muse.core import config
    try:
        cfg = config.validated_config()
    except config.ConfigError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2) from exc
    server_url = server or cfg.get("client.server_url")
    clean_token = token.strip() if isinstance(token, str) else ""
    effective_token = clean_token or (cfg.get("auth.token") or "").strip() or None
    raise typer.Exit(run_mcp_server(
        http=http, port=port, server_url=server_url,
        token=effective_token, filter_kind=filter_kind.value,
    ) or 0)


# Hidden internal commands invoked by the supervisor as subprocesses.
# They never show up in `muse --help` and aren't documented for users.

@app.command("_worker", hidden=True)
def _worker(
    port: Annotated[int, typer.Option()],
    model: Annotated[
        list[str],
        typer.Option(help="model to load (repeatable)"),
    ],
    host: Annotated[str, typer.Option()] = "127.0.0.1",
    device: Annotated[Device, typer.Option()] = Device.auto,
) -> None:
    """internal: run a single worker (invoked by `muse serve`)."""
    from muse.cli_impl.worker import run_worker
    raise typer.Exit(run_worker(
        host=host, port=port, models=model, device=device.value,
    ) or 0)


@app.command("_probe_worker", hidden=True)
def _probe_worker(
    model: Annotated[str, typer.Option()],
    device: Annotated[str, typer.Option()] = "auto",
    no_inference: Annotated[
        bool,
        typer.Option("--no-inference", help="load only; skip inference"),
    ] = False,
) -> None:
    """internal: run a probe in this venv (invoked by the server's probe job)."""
    from muse.cli_impl.probe_worker import run_probe_worker
    raise typer.Exit(run_probe_worker(
        model_id=model, device=device, run_inference=not no_inference,
    ) or 0)


def main(argv: list[str] | None = None) -> int:
    """Programmatic entry point. Accepts argv override for tests.

    `standalone_mode=False` lets us translate `typer.Exit` into a
    return code instead of letting click call `sys.exit`. The price
    is that any other click exception (`NoArgsIsHelpError` when the
    user runs `muse` with no subcommand; `UsageError` for bad flags;
    `Abort` for SIGINT) also propagates here. We catch the click
    base class `ClickException` and use its `exit_code`.

    Critically, with `standalone_mode=False` neither click nor typer's
    own `_main` override ever calls `ClickException.show()` -- both
    just re-raise (see `click.core.BaseCommand.main` and
    `typer.core._main`'s `if not standalone_mode: raise` branches).
    Rendering the error is therefore entirely our job here; skipping
    `e.show()` (a past bug) meant every usage error (unknown
    command/option, missing argument, bad value) exited nonzero with
    completely empty stdout+stderr on the shipped `muse` binary.
    `NoArgsIsHelpError` is the one exception already visible before we
    get here: typer's rich help renderer prints as a side effect of
    building `ctx.get_help()` while the exception is constructed, so
    calling `.show()` on it too only adds a harmless blank line to
    stderr, not a duplicate help render.
    """
    import click
    _click_exceptions = [click.exceptions.ClickException]
    try:
        # typer >= 0.26 vendors click as `typer._click`; its exception
        # classes are DISTINCT from the installed click package's, so
        # catching only `click.exceptions.ClickException` lets every
        # usage error escape as an uncaught traceback on the shipped
        # `muse` binary. Catch both hierarchies.
        from typer import _click as _typer_click
        _click_exceptions.append(_typer_click.exceptions.ClickException)
    except ImportError:
        pass  # older typer: the installed click IS typer's click
    _click_exceptions = tuple(_click_exceptions)
    try:
        rv = app(args=argv, standalone_mode=False)
        # With standalone_mode=False, click catches `typer.Exit` itself and
        # *returns* its exit code as app()'s return value (it does not
        # re-raise). Honor that int so a command's `raise typer.Exit(2)`
        # actually exits 2 on the real `muse` binary; a normal command
        # returns None -> 0. (Subprocess tests use `python -m muse.cli` ->
        # app() in standalone mode, so they never exercised this path.)
        return rv if isinstance(rv, int) and not isinstance(rv, bool) else 0
    except typer.Exit as e:
        return e.exit_code
    except SystemExit as e:
        return int(e.code) if e.code is not None else 0
    except _click_exceptions as e:
        # Render the error/usage message ourselves: standalone_mode=False
        # suppresses click's own show()+sys.exit() so nothing gets
        # printed otherwise (see docstring above).
        e.show()
        return e.exit_code


if __name__ == "__main__":
    app()
