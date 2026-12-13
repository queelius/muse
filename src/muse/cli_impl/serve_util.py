"""Shared uvicorn construction for the supervisor gateway and workers.

Both `muse serve` (the supervisor's gateway on port 8000) and each
per-model worker run a FastAPI app under uvicorn. Historically both
called ``uvicorn.run(app, host=..., port=...)`` directly, which builds a
``uvicorn.Config`` with ``timeout_graceful_shutdown=None``.

A None graceful timeout means the FIRST Ctrl-C (SIGINT) waits FOREVER for
any in-flight connection to drain before the process exits. In muse that
is trivial to trigger: an SSE chat stream, a long-running inference, or
even an idle keep-alive socket held open by an OpenAI-SDK client or a
browser tab. Until the connection closes, the process stays alive holding
its listen port, so `muse serve` cannot be restarted without manually
killing the stuck process.

This module builds the uvicorn server with a BOUNDED graceful-shutdown
timeout so the first Ctrl-C always exits within a fixed window (uvicorn
cancels any still-running request handlers once the window elapses). A
second Ctrl-C remains an immediate force-quit, unchanged.
"""
from __future__ import annotations

import signal
import ssl
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache

import uvicorn

from muse.core import config

# Default seconds uvicorn waits for in-flight requests to drain on
# shutdown before cancelling them and exiting. Finite (never None), so
# Ctrl-C can never hang forever. Override with MUSE_SHUTDOWN_GRACE_SECONDS
# (e.g. "1" for near-instant dev restarts, or a larger value to let a
# genuine in-flight generation finish during a rolling restart).
_DEFAULT_GRACE_SECONDS = 10.0


@cache
def worker_ssl_context() -> ssl.SSLContext:
    """Reuse trust setup across HTTPX calls to loopback workers.

    HTTPX constructs an SSL context even for plain HTTP. Sharing just
    this context keeps cookies and connections local to each client.
    """
    return ssl.create_default_context()


class _ShutdownAwareServer(uvicorn.Server):
    """Own handled signals until Uvicorn returns to Muse's cleanup."""

    def __init__(
        self,
        config: uvicorn.Config,
        shutdown_event: threading.Event | None = None,
    ) -> None:
        super().__init__(config)
        self._muse_shutdown_event = shutdown_event

    def handle_exit(self, sig: int, frame) -> None:
        if self._muse_shutdown_event is not None:
            self._muse_shutdown_event.set()
        super().handle_exit(sig, frame)
        if self.force_exit:
            # Newer asyncio servers wait for active transports on wait_closed.
            # Cancel the handlers too so force-quit can reach supervisor cleanup.
            for task in tuple(self.server_state.tasks):
                task.cancel()

    @contextmanager
    def capture_signals(self) -> Iterator[None]:
        # Embedded/background-thread servers cannot install signal handlers.
        if threading.current_thread() is not threading.main_thread():
            yield
            return

        previous = {
            sig: signal.signal(sig, self.handle_exit)
            for sig in uvicorn.server.HANDLED_SIGNALS
        }
        try:
            yield
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
        # Uvicorn normally replays captured signals here. Replaying SIGTERM
        # with its default handler terminates Python before the supervisor's
        # finally can stop workers, release leases, and unregister resources.
        # handle_exit already requested bounded shutdown (including the
        # existing second-SIGINT force-exit behavior), so consume the signal.


def shutdown_grace_seconds() -> float:
    """Resolve the graceful-shutdown window from the config registry.

    The registry rejects non-numeric, negative and non-finite values (an
    `inf` grace is precisely the hang-forever behavior this module exists
    to prevent), so an unset or invalid value lands on the default here.
    """
    value = config.get("server.shutdown_grace_seconds")
    return _DEFAULT_GRACE_SECONDS if value is None else value


def build_uvicorn_server(
    app,
    *,
    host: str,
    port: int,
    shutdown_event: threading.Event | None = None,
) -> uvicorn.Server:
    """Construct a uvicorn.Server with a bounded graceful-shutdown timeout.

    Callers run it with ``.run()`` (blocking, owns SIGINT/SIGTERM while
    serving). Handled signals are not replayed before caller cleanup.
    When supplied, `shutdown_event` is set before graceful draining.
    """
    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_config=None,
        timeout_graceful_shutdown=shutdown_grace_seconds(),
    )
    return _ShutdownAwareServer(config, shutdown_event=shutdown_event)


def run_uvicorn(
    app,
    *,
    host: str,
    port: int,
    shutdown_event: threading.Event | None = None,
) -> None:
    """Blocking uvicorn run with a bounded graceful-shutdown timeout.

    Drop-in replacement for ``uvicorn.run(app, host=host, port=port,
    log_config=None)`` that guarantees Ctrl-C exits within
    ``shutdown_grace_seconds()`` even with lingering connections. A supplied
    `shutdown_event` is signalled immediately on SIGINT/SIGTERM.
    """
    try:
        build_uvicorn_server(
            app,
            host=host,
            port=port,
            shutdown_event=shutdown_event,
        ).run()
    except KeyboardInterrupt:
        # Defensive compatibility for runners that still raise on Ctrl-C.
        # Our capture_signals consumes handled SIGINT, but keep the same
        # quiet KeyboardInterrupt behavior as uvicorn.run().
        pass
