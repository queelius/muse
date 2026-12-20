"""unless_disconnected: abandon work whose HTTP client has gone away."""
from __future__ import annotations

import asyncio
import sys

import pytest

from muse.core.disconnect import ClientDisconnected, unless_disconnected


class FakeRequest:
    """receive() blocks until `leave()`, then reports http.disconnect."""

    def __init__(self):
        self.gone = asyncio.Event()

    def leave(self):
        self.gone.set()

    async def receive(self):
        await self.gone.wait()
        return {"type": "http.disconnect"}


async def test_returns_the_result_when_the_client_stays():
    async def work():
        return 7

    assert await unless_disconnected(FakeRequest(), work()) == 7


async def test_propagates_the_work_error():
    async def work():
        raise KeyError("x")

    with pytest.raises(KeyError):
        await unless_disconnected(FakeRequest(), work())


async def test_disconnect_cancels_the_work():
    request = FakeRequest()
    cancelled = asyncio.Event()

    async def work():
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    task = asyncio.ensure_future(unless_disconnected(request, work()))
    await asyncio.sleep(0.01)
    request.leave()
    with pytest.raises(ClientDisconnected):
        await asyncio.wait_for(task, 5)
    assert cancelled.is_set()


async def test_other_messages_are_not_a_disconnect():
    messages = [{"type": "http.request", "body": b"", "more_body": False}]
    gone = asyncio.Event()

    class Request:
        async def receive(self):
            if messages:
                return messages.pop()
            await gone.wait()
            return {"type": "http.disconnect"}

    async def work():
        await asyncio.sleep(0.02)
        return "done"

    assert await unless_disconnected(Request(), work()) == "done"


async def test_cancelling_the_caller_cancels_the_work():
    cancelled = asyncio.Event()

    async def work():
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    task = asyncio.ensure_future(unless_disconnected(FakeRequest(), work()))
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cancelled.is_set()


async def test_a_failing_receive_channel_is_not_a_disconnect():
    class Broken:
        async def receive(self):
            raise RuntimeError("Unexpected message received")

    async def work():
        await asyncio.sleep(0.01)
        return "done"

    assert await unless_disconnected(Broken(), work()) == "done"


class _SlowTeardownRequest:
    """receive() pauses in CancelledError teardown until `allow_teardown` is set."""

    def __init__(self):
        self.teardown_started = asyncio.Event()
        self.allow_teardown = asyncio.Event()
        self.teardown_finished = asyncio.Event()

    async def receive(self):
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            self.teardown_started.set()
            await self.allow_teardown.wait()
            self.teardown_finished.set()
            raise


async def test_outer_cancellation_during_watcher_teardown_is_preserved():
    request = _SlowTeardownRequest()

    async def work():
        return "result-must-not-return"

    task = asyncio.create_task(unless_disconnected(request, work()))
    await request.teardown_started.wait()
    task.cancel()
    await asyncio.sleep(0)
    request.allow_teardown.set()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert request.teardown_finished.is_set()


@pytest.mark.skipif(
    sys.version_info < (3, 11),
    reason="asyncio.timeout requires Python 3.11+",
)
async def test_outer_timeout_during_watcher_teardown_is_preserved():
    request = _SlowTeardownRequest()

    async def work():
        return "result-must-not-return"

    async def runner():
        async with asyncio.timeout(None) as cm:
            async def trigger_cancel():
                await request.teardown_started.wait()
                cm.reschedule(asyncio.get_running_loop().time())
                await asyncio.sleep(0)
                request.allow_teardown.set()

            helper = asyncio.create_task(trigger_cancel())
            try:
                return await unless_disconnected(request, work())
            finally:
                await helper

    with pytest.raises(TimeoutError):
        await runner()
    assert request.teardown_finished.is_set()
