"""A real admin HTTP server on loopback, for tests of the generated CLI.

The management CLI is a client of a running `muse serve`. Tests that drive
`muse.cli.main` (in-process) or `python -m muse.cli` (a subprocess) use the
`admin_server` fixture: it serves the generated admin router from a thread in
the test process, so handlers see the test's environment (its temporary
catalog and config), and points MUSE_SERVER and MUSE_ADMIN_TOKEN at it.
"""
from __future__ import annotations

import socket
import threading
import time
from contextlib import contextmanager
from typing import Iterator

TOKEN = "cli-test-admin-token"


def build_app():
    from fastapi import FastAPI

    from muse.admin.errors import install_admin_error_handler
    from muse.admin.routes import build_admin_router
    from muse.core.auth_middleware import AuthAdmissionMiddleware

    app = FastAPI()
    app.add_middleware(AuthAdmissionMiddleware)
    app.include_router(build_admin_router())
    install_admin_error_handler(app)
    return app


@contextmanager
def serve_admin(app=None) -> Iterator[str]:
    """Serve ``app`` (default: the admin router) on a free loopback port."""
    import uvicorn

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(
        app or build_app(), host="127.0.0.1", port=port,
        log_level="warning", lifespan="off",
    ))
    server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
    thread = threading.Thread(target=server.run, daemon=True, name="test-admin-server")
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        if time.monotonic() > deadline or not thread.is_alive():
            raise RuntimeError("test admin server did not start")
        time.sleep(0.01)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=10)
