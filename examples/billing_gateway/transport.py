"""Bound pending gateway HTTP work and settle streamed responses on every exit."""

from __future__ import annotations

import time

import anyio
import httpx
from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse


class AdmissionMiddleware:
    def __init__(self, app, *, admin_check, max_body: int, concurrency: int, upload_seconds: float):
        self.app = app
        self.admin_check = admin_check
        self.max_body = max_body
        self.concurrency = concurrency
        self.upload_seconds = upload_seconds
        self.active = 0

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        request = Request(scope)
        if scope["path"].startswith("/gateway/admin/"):
            denied = self.admin_check(request, request.headers.get("authorization"))
            if denied is not None:
                return await denied(scope, receive, send)
        if self.active >= self.concurrency:
            return await JSONResponse({"error": {"code": "gateway_busy"}}, 503)(
                scope, receive, send
            )
        try:
            declared = int(request.headers.get("content-length", 0))
        except ValueError:
            return await JSONResponse({"error": {"code": "invalid_length"}}, 400)(
                scope, receive, send
            )
        if declared < 0 or declared > self.max_body:
            return await JSONResponse({"error": {"code": "request_too_large"}}, 413)(
                scope, receive, send
            )
        self.active += 1
        remaining = self.max_body
        deadline = time.monotonic() + self.upload_seconds
        complete = False

        async def limited_receive():
            nonlocal remaining, complete
            if complete:
                return await receive()
            try:
                with anyio.fail_after(max(0, deadline - time.monotonic())):
                    message = await receive()
            except TimeoutError:
                raise HTTPException(408, "upload deadline exceeded") from None
            remaining -= len(message.get("body", b""))
            if remaining < 0:
                raise HTTPException(413, "request body too large")
            complete = not message.get("more_body", False)
            return message

        try:
            return await self.app(scope, limited_receive, send)
        finally:
            self.active -= 1


class SettledStream(StreamingResponse):
    """Own the upstream response even if the downstream send fails before iteration."""

    def __init__(self, *args, finalize, deadline: float, **kwargs):
        self.finalize = finalize
        self.deadline = deadline
        super().__init__(*args, **kwargs)

    async def __call__(self, scope, receive, send):
        delivery_status = 499

        async def counted_send(message):
            nonlocal delivery_status
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                delivery_status = self.status_code

        try:
            with anyio.fail_after(max(0, self.deadline - time.monotonic())):
                await super().__call__(scope, receive, counted_send)
        except TimeoutError:
            delivery_status = 504
            raise
        except httpx.HTTPError:
            delivery_status = 502
            raise
        finally:
            with anyio.CancelScope(shield=True):
                await self.finalize(delivery_status)
