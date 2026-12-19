"""CLI entry for ``muse mcp``.

Probes the muse server at startup, builds an MCPServer, runs in stdio
(default) or Streamable HTTP mode. The argparse handler in ``muse.cli`` routes
here.

Heavy imports live inside the function so ``muse --help`` stays cheap.
"""
from __future__ import annotations

import asyncio
import logging
import sys

from muse.core import config

log = logging.getLogger("muse.mcp.cli")


def run_mcp_server(
    *,
    http: bool,
    port: int,
    server_url: str,
    token: str | None,
    filter_kind: str,
) -> int:
    """Synchronous entry used by the argparse handler.

    Returns the process exit code; 0 on clean shutdown.
    """
    try:
        from muse.mcp.client import MuseClient
        from muse.mcp.server import MCPServer
    except ImportError as e:
        print(
            f"error: muse mcp requires the mcp Python package "
            f"(install via `pip install 'museq[mcp]'`). Original: {e}",
            file=sys.stderr,
        )
        return 2

    clean_token = token.strip() if isinstance(token, str) else ""
    effective_token = clean_token or (config.get("auth.token") or "").strip()
    token_arg = effective_token or None

    # Probe muse server reachability. Failure is a warning, not fatal:
    # muse may come up later, and the MCP client should not refuse to
    # register tools just because the gateway isn't listening yet.
    client = MuseClient(server_url=server_url, token=token_arg)
    try:
        client.health()
    except Exception as e:  # noqa: BLE001
        print(
            f"warning: could not reach muse server at {server_url}: {e}",
            file=sys.stderr,
        )

    if not http and not effective_token:
        print(
            f"warning: --filter {filter_kind} without MUSE_TOKEN; "
            "protected server routes will return 401 missing_token "
            "(or 503 if the server has no tokens configured) and "
            "unauthenticated discovery may register 0 generated inference tools",
            file=sys.stderr,
        )

    try:
        server = MCPServer(client=client, filter_kind=filter_kind)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    if http and not effective_token:
        print(
            "error: MCP HTTP transport requires a bearer token. "
            "Set MUSE_TOKEN (or pass --token) before starting `muse mcp --http`.",
            file=sys.stderr,
        )
        return 1

    try:
        if http:
            print(
                f"muse mcp Streamable HTTP on http://127.0.0.1:{port}/mcp "
                f"({len(server.tools)} tools, filter={filter_kind})",
                file=sys.stderr,
            )
            asyncio.run(
                server.run_http(host="127.0.0.1", port=port, token=token_arg)
            )
        else:
            # Stdio mode: avoid printing to stdout (it's the wire).
            print(
                f"muse mcp stdio ({len(server.tools)} tools, filter={filter_kind})",
                file=sys.stderr,
            )
            asyncio.run(server.run_stdio())
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 0
    return 0
