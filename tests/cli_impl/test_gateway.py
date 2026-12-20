"""Tests for the gateway proxy FastAPI app."""
import asyncio
import ssl
from unittest.mock import ANY, AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

from muse.cli_impl.gateway import (
    RequestBodyLimitMiddleware,
    _prefetch_worker_response,
    _proxy_headers,
    extract_model_from_request,
    build_gateway,
    WorkerRoute,
)
from muse.cli_impl.supervisor import SupervisorState, WorkerSpec
from muse.cli_impl.worker_identity import ACCESS_HEADER, access_token


@pytest.fixture(autouse=True)
def _open_inference_for_proxy_tests(monkeypatch):
    """Non-auth proxy tests exercise routing/forwarding; auth tests override."""
    monkeypatch.setenv("MUSE_ANONYMOUS_SCOPE", "discovery | inference | batches")


# Models served by the most recent `_gateway`; the autouse fixture below
# resolves their manifests.
_ROUTED: dict[str, int] = {}


def _gateway(routes, **kwargs):
    """A gateway whose running workers serve `routes`.

    Each route becomes a running WorkerSpec (aggregation fans out to it)
    and a director that hands out its port, so requests take the real
    director path (`_route_via_director`).
    """
    state = SupervisorState(workers=[], device="cpu")
    _ROUTED.clear()
    for route in routes:
        port = int(route.worker_url.rsplit(":", 1)[1])
        spec = WorkerSpec(models=[route.model_id], python_path="/p", port=port)
        spec.status = "running"
        state.workers.append(spec)
        _ROUTED[route.model_id] = port
    ports = dict(_ROUTED)
    director = MagicMock()
    director.acquire.side_effect = lambda model_id, *, manifest: ports[model_id]
    state.director = director
    return build_gateway(state=state, **kwargs)


@pytest.fixture(autouse=True)
def _manifests_for_routed_models(monkeypatch):
    def get_manifest(model_id):
        if model_id not in _ROUTED:
            raise KeyError(model_id)
        modality = "audio/transcription" if "whisper" in model_id else "audio/speech"
        return {"model_id": model_id, "modality": modality, "capabilities": {}}

    monkeypatch.setattr("muse.cli_impl.gateway.get_manifest", get_manifest)
    yield
    _ROUTED.clear()


class _RawResponse:
    """Minimal httpx response stream double for bounded relay tests."""

    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = chunks
        self.chunk_size = None

    def aiter_raw(self, *, chunk_size=None):
        self.chunk_size = chunk_size

        async def _chunks():
            for chunk in self.chunks:
                yield chunk

        return _chunks()


def test_proxy_headers_strip_standard_and_connection_named_hops():
    headers = {
        "Host": "worker.invalid",
        "Connection": "keep-alive, x-private-hop",
        "Keep-Alive": "timeout=5",
        "X-Private-Hop": "do-not-forward",
        "X-End-To-End": "preserve",
    }

    assert _proxy_headers(
        headers, exclude=frozenset({"host"}),
    ) == [(b"X-End-To-End", b"preserve")]


@pytest.mark.asyncio
async def test_worker_response_prefetch_buffers_only_under_limit():
    response = _RawResponse([b"ab", b"cd"])
    content, prefix, iterator = await _prefetch_worker_response(
        response, limit=4,
    )

    assert content == b"abcd"
    assert prefix == []
    assert iterator is None
    assert response.chunk_size == 64 * 1024


@pytest.mark.asyncio
async def test_worker_response_prefetch_hands_off_oversized_body():
    response = _RawResponse([b"abc", b"def", b"ghi"])
    content, prefix, iterator = await _prefetch_worker_response(
        response, limit=4,
    )

    assert content is None
    assert prefix == [b"abc", b"def"]
    assert b"".join([chunk async for chunk in iterator]) == b"ghi"


@pytest.mark.asyncio
async def test_large_non_sse_response_streams_and_releases_after_consumption():
    from fastapi.responses import StreamingResponse
    from muse.cli_impl.gateway import _forward

    chunks = [b"a" * 600_000, b"b" * 600_000, b"tail"]
    upstream = _RawResponse(chunks)
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.headers = {"content-type": "application/octet-stream"}
    mock_response.aiter_raw = upstream.aiter_raw

    stream_ctx = MagicMock()
    stream_ctx.__aenter__ = AsyncMock(return_value=mock_response)
    stream_ctx.__aexit__ = AsyncMock(return_value=None)
    mock_client = MagicMock()
    mock_client.stream.return_value = stream_ctx
    mock_client.aclose = AsyncMock()
    request = MagicMock()
    request.body = AsyncMock(return_value=b"")
    request.headers = {}
    request.method = "GET"
    request.query_params = {}
    director = MagicMock()

    with patch(
        "muse.cli_impl.gateway.httpx.AsyncClient",
        return_value=mock_client,
    ):
        response = await _forward(
            request,
            "http://127.0.0.1:9001/artifact",
            1.0,
            release=lambda: director.release("artifact-model"),
        )

    assert isinstance(response, StreamingResponse)
    director.release.assert_not_called()
    body = b"".join([chunk async for chunk in response.body_iterator])
    assert body == b"".join(chunks)
    director.release.assert_called_once_with("artifact-model")
    stream_ctx.__aexit__.assert_awaited_once()
    mock_client.aclose.assert_awaited_once()


@pytest.mark.asyncio
async def test_director_release_when_stream_context_creation_fails():
    from muse.cli_impl.gateway import _forward

    request = MagicMock()
    request.body = AsyncMock(return_value=b"")
    request.headers = {}
    request.method = "GET"
    request.query_params = {}
    director = MagicMock()
    mock_client = MagicMock()
    mock_client.stream.side_effect = ValueError("invalid worker URL")
    mock_client.aclose = AsyncMock()

    with patch(
        "muse.cli_impl.gateway.httpx.AsyncClient",
        return_value=mock_client,
    ):
        with pytest.raises(ValueError, match="invalid worker URL"):
            await _forward(
                request,
                "invalid://worker",
                1.0,
                release=lambda: director.release("broken-model"),
            )

    director.release.assert_called_once_with("broken-model")
    mock_client.aclose.assert_awaited_once()


class TestExtractModel:
    @pytest.mark.asyncio
    async def test_extracts_model_from_json_body(self):
        """POST with JSON body: model is body['model']."""
        request = MagicMock()
        request.method = "POST"
        request.headers = {"content-type": "application/json"}
        request.body = AsyncMock(return_value=b'{"input":"hi","model":"bark-small"}')
        model = await extract_model_from_request(request)
        assert model == "bark-small"

    @pytest.mark.asyncio
    async def test_returns_none_when_body_has_no_model(self):
        request = MagicMock()
        request.method = "POST"
        request.headers = {"content-type": "application/json"}
        request.body = AsyncMock(return_value=b'{"input":"hi"}')
        model = await extract_model_from_request(request)
        assert model is None

    @pytest.mark.asyncio
    async def test_extracts_model_from_query_on_get(self):
        request = MagicMock()
        request.method = "GET"
        request.query_params = {"model": "kokoro-82m"}
        model = await extract_model_from_request(request)
        assert model == "kokoro-82m"

    @pytest.mark.asyncio
    async def test_extract_model_reads_delete_query(self):
        request = MagicMock()
        request.method = "DELETE"
        request.query_params = {"model": "qwen3-tts-0.6b-base"}
        model = await extract_model_from_request(request)
        assert model == "qwen3-tts-0.6b-base"

    @pytest.mark.asyncio
    async def test_returns_none_when_get_has_no_query_model(self):
        request = MagicMock()
        request.method = "GET"
        request.query_params = {}
        model = await extract_model_from_request(request)
        assert model is None

    @pytest.mark.asyncio
    async def test_returns_none_when_body_is_invalid_json(self):
        request = MagicMock()
        request.method = "POST"
        request.headers = {"content-type": "application/json"}
        request.body = AsyncMock(return_value=b'not json at all')
        model = await extract_model_from_request(request)
        assert model is None

    @pytest.mark.asyncio
    async def test_returns_none_for_unknown_content_type(self):
        """text/plain (or any non-JSON, non-multipart) returns None."""
        request = MagicMock()
        request.method = "POST"
        request.headers = {"content-type": "text/plain"}
        model = await extract_model_from_request(request)
        assert model is None

    @pytest.mark.asyncio
    async def test_extracts_model_from_multipart_form_body(self, monkeypatch):
        """POST with multipart/form-data: model is form['model'].

        OpenAI's audio.transcriptions / audio.translations / images.edits
        / images.variations endpoints all use multipart and put the model
        in a form field, so the gateway must support extraction here.
        """
        from starlette.datastructures import UploadFile
        from starlette.requests import Request

        closed = []
        close = UploadFile.close

        async def track_close(upload):
            await close(upload)
            closed.append(upload)

        monkeypatch.setattr(UploadFile, "close", track_close)
        body = (
            b"--boundary\r\n"
            b'Content-Disposition: form-data; name="model"\r\n\r\n'
            b"whisper-tiny\r\n"
            b"--boundary\r\n"
            b'Content-Disposition: form-data; name="file"; filename="a.wav"\r\n'
            b"Content-Type: audio/wav\r\n\r\n"
            b"FAKEWAVBYTES\r\n"
            b"--boundary--\r\n"
        )
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/v1/audio/transcriptions",
            "headers": [
                (b"content-type", b"multipart/form-data; boundary=boundary"),
                (b"content-length", str(len(body)).encode()),
            ],
            "query_string": b"",
        }
        sent = False
        async def receive():
            nonlocal sent
            if sent:
                return {"type": "http.disconnect"}
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}

        request = Request(scope, receive=receive)
        model = await extract_model_from_request(request)
        assert model == "whisper-tiny"
        upload, = closed
        assert upload.file.closed is True
        assert upload.size == 0
        assert await request.body() == body

    @pytest.mark.parametrize("last_is_file", [False, True])
    async def test_multipart_routing_skips_file_data_but_respects_field_order(
        self, last_is_file, monkeypatch,
    ):
        from starlette.datastructures import UploadFile
        from starlette.requests import Request

        write = AsyncMock()
        monkeypatch.setattr(UploadFile, "write", write)
        last = b'; filename="spoof.txt"' if last_is_file else b""
        body = (
            b'--b\r\nContent-Disposition: form-data; name="model"\r\n\r\nfirst\r\n'
            b'--b\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n\r\n'
            + b"A" * (2 * 1024 * 1024)
            + b'\r\n--b\r\nContent-Disposition: form-data; name="model"' + last
            + b"\r\n\r\nsecond\r\n--b--\r\n"
        )
        scope = {
            "type": "http", "method": "POST",
            "headers": [(b"content-type", b"multipart/form-data; boundary=b")],
        }
        receive = AsyncMock(return_value={"type": "http.request", "body": body})
        request = Request(scope, receive=receive)
        assert await extract_model_from_request(request) == (None if last_is_file else "second")
        write.assert_not_awaited()
        assert await request.body() == body
        receive.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_returns_none_when_multipart_body_has_no_model_field(self):
        """A multipart body without a `model` form field returns None."""
        from starlette.requests import Request

        body = (
            b"--boundary\r\n"
            b'Content-Disposition: form-data; name="file"; filename="a.wav"\r\n'
            b"Content-Type: audio/wav\r\n\r\n"
            b"FAKEWAVBYTES\r\n"
            b"--boundary--\r\n"
        )
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/v1/audio/transcriptions",
            "headers": [
                (b"content-type", b"multipart/form-data; boundary=boundary"),
                (b"content-length", str(len(body)).encode()),
            ],
            "query_string": b"",
        }
        sent = False
        async def receive():
            nonlocal sent
            if sent:
                return {"type": "http.disconnect"}
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}

        request = Request(scope, receive=receive)
        model = await extract_model_from_request(request)
        assert model is None


class TestWorkerRoute:
    def test_worker_route_stores_model_and_url(self):
        r = WorkerRoute(model_id="bark-small", worker_url="http://127.0.0.1:9001")
        assert r.model_id == "bark-small"
        assert r.worker_url == "http://127.0.0.1:9001"


class TestBoundedRequestBody:
    @pytest.mark.asyncio
    async def test_replays_original_chunks_then_passes_through_disconnect(self):
        chunks = [bytes(64 * 1024), bytes(32 * 1024)]
        receive = AsyncMock(side_effect=[
            {"type": "http.request", "body": chunks[0], "more_body": True},
            {"type": "http.request", "more_body": True},
            {"type": "http.request", "body": chunks[1], "more_body": True},
            {"type": "http.request", "body": b""},
            {"type": "http.disconnect"},
        ])

        async def downstream(scope, replay, send):
            # Even chunked requests must be checked in full before dispatch.
            assert receive.await_count == 4
            for i, chunk in enumerate(chunks):
                message = await replay()
                assert message["type"] == "http.request"
                assert message["body"] is chunk
                assert message["more_body"] is (i == 0)
            assert await replay() == {"type": "http.disconnect"}

        await RequestBodyLimitMiddleware(downstream, limit=96 * 1024)(
            {"type": "http"}, receive, None,
        )

    @pytest.mark.asyncio
    async def test_tiny_fragments_replay_in_bounded_blocks(self):
        data = bytes(range(256)) * 256
        parts = iter(data)

        async def receive():
            byte = next(parts, None)
            return {
                "type": "http.request",
                "body": bytes([byte]) if byte is not None else b"",
                "more_body": byte is not None,
            }

        async def downstream(scope, replay, send):
            chunks = []
            while True:
                message = await replay()
                assert type(message["body"]) is bytes
                chunks.append(message["body"])
                if not message["more_body"]:
                    break
            assert b"".join(chunks) == data
            assert len(chunks) <= 16

        await RequestBodyLimitMiddleware(downstream, limit=len(data))(
            {"type": "http"}, receive, None,
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("disconnected", [True, False])
    async def test_empty_body_and_disconnect_while_reading(self, disconnected):
        messages = (
            [{"type": "http.request", "body": b"part", "more_body": True},
             {"type": "http.disconnect"}]
            if disconnected else [{"type": "http.request"}]
        )

        async def downstream(scope, replay, send):
            if disconnected:
                assert await replay() == {"type": "http.disconnect"}
            else:
                assert await replay() == {
                    "type": "http.request", "body": b"", "more_body": False,
                }

        await RequestBodyLimitMiddleware(downstream, limit=8)(
            {"type": "http"}, AsyncMock(side_effect=messages), None,
        )

    @pytest.mark.asyncio
    async def test_global_middleware_rejects_chunked_body_before_route(self):
        called = False

        async def downstream(_scope, _receive, _send):
            nonlocal called
            called = True

        messages = iter([
            {"type": "http.request", "body": b"1234", "more_body": True},
            {"type": "http.request", "body": b"5678", "more_body": False},
        ])
        sent = []

        async def receive():
            return next(messages)

        async def send(message):
            sent.append(message)

        middleware = RequestBodyLimitMiddleware(downstream, limit=7)
        await middleware(
            {
                "type": "http",
                "method": "POST",
                "path": "/v1/admin/example",
                "headers": [],
            },
            receive,
            send,
        )

        assert called is False
        assert sent[0]["status"] == 413
        assert b"request_too_large" in sent[1]["body"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("method,refused", [
        ("GET", True), ("HEAD", True), ("DELETE", True),
        ("POST", False), ("PUT", False), ("PATCH", False),
    ])
    async def test_methods_without_payloads_get_a_small_body_cap(self, method, refused):
        reached = []

        async def downstream(_scope, replay, _send):
            reached.append(len((await replay())["body"]))

        body = b"x" * (RequestBodyLimitMiddleware._BODYLESS_LIMIT + 1)
        sent = []

        async def receive():
            return {"type": "http.request", "body": body, "more_body": False}

        async def send(message):
            sent.append(message)

        middleware = RequestBodyLimitMiddleware(downstream, limit=4 * len(body))
        await middleware(
            {"type": "http", "method": method, "path": "/health", "headers": []},
            receive,
            send,
        )

        if refused:
            assert not reached
            assert sent[0]["status"] == 413
            assert b"request_too_large" in sent[1]["body"]
        else:
            assert reached == [len(body)]
            assert not sent
        assert middleware.used == 0


class TestBuildGateway:
    def test_returns_fastapi_app(self):
        from fastapi import FastAPI
        app = _gateway([])
        assert isinstance(app, FastAPI)

    def test_worker_ports_are_not_exposed(self):
        """R16: /_gateway-info (unauthenticated, listed internal worker
        ports) is gone; unknown paths now 404 before routing."""
        routes = [WorkerRoute("bark-small", "http://127.0.0.1:9001")]
        r = TestClient(_gateway(routes)).get("/_gateway-info")
        assert r.status_code == 404
        assert r.json()["error"]["code"] == "not_found"
        assert "9001" not in r.text

    def test_favicon_returns_204(self):
        r = TestClient(_gateway([])).get("/favicon.ico")
        assert r.status_code == 204

    def test_unknown_route_returns_404_with_suggestion_and_never_acquires(self):
        routes = [WorkerRoute("bark-small", "http://127.0.0.1:9001")]
        app = _gateway(routes)
        client = TestClient(app)

        # Even with a valid model, a typo'd URL must 404 immediately without
        # triggering director.acquire or a cold load.
        r = client.post("/v1/audio/align", json={"model": "bark-small"})
        assert r.status_code == 404
        body = r.json()["error"]
        assert body["code"] == "not_found"
        assert "/v1/audio/alignments" in body["message"]
        app.state.routes_state.director.acquire.assert_not_called()

    def test_wrong_method_returns_405_and_never_acquires(self):
        routes = [WorkerRoute("bark-small", "http://127.0.0.1:9001")]
        app = _gateway(routes)
        client = TestClient(app)

        r = client.get("/v1/audio/speech", params={"model": "bark-small"})
        assert r.status_code == 405
        assert r.headers.get("allow") == "POST"
        assert r.json()["error"]["code"] == "method_not_allowed"
        app.state.routes_state.director.acquire.assert_not_called()

    def test_modality_mismatch_returns_400_and_never_acquires(self):
        routes = [WorkerRoute("bark-small", "http://127.0.0.1:9001")]
        app = _gateway(routes)
        client = TestClient(app)

        r = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("a.wav", b"FAKEWAV", "audio/wav")},
            data={"model": "bark-small"},
        )
        assert r.status_code == 400
        body = r.json()["error"]
        assert body["code"] == "modality_mismatch"
        assert "audio/speech" in body["message"]
        assert "POST /v1/audio/speech" in body["message"]
        app.state.routes_state.director.acquire.assert_not_called()


class TestProxy:
    def test_proxy_rejects_oversized_body_before_outbound_http(self):
        routes = [
            WorkerRoute(
                model_id="bark-small", worker_url="http://127.0.0.1:9001",
            )
        ]
        app = _gateway(routes, max_request_body_bytes=48)
        client = TestClient(app)

        with patch("muse.cli_impl.gateway.httpx.AsyncClient") as mock_client_cls:
            response = client.post(
                "/v1/audio/speech",
                json={"model": "bark-small", "input": "x" * 128},
            )

        assert response.status_code == 413
        assert response.json()["error"]["code"] == "request_too_large"
        mock_client_cls.assert_not_called()

    def test_explicit_route_is_also_protected_by_global_body_limit(self):
        app = _gateway([], max_request_body_bytes=8)
        client = TestClient(app)

        response = client.request("GET", "/v1/models", content=b"x" * 9)

        assert response.status_code == 413
        assert response.json()["error"]["code"] == "request_too_large"

    @pytest.mark.parametrize("model", [[], {}, 1, True, "", " " * 3])
    def test_non_string_or_empty_model_returns_invalid_model(self, model):
        app = _gateway([
            WorkerRoute(
                model_id="bark-small",
                worker_url="http://127.0.0.1:9001",
            ),
        ])
        client = TestClient(app)

        with patch("muse.cli_impl.gateway.httpx.AsyncClient") as outbound:
            response = client.post(
                "/v1/audio/speech",
                json={"model": model, "input": "hi"},
            )

        assert response.status_code == 400
        assert response.json()["error"]["code"] == "invalid_model"
        outbound.assert_not_called()

    def test_overlong_model_returns_invalid_model(self):
        app = _gateway([])
        response = TestClient(app).post(
            "/v1/audio/speech",
            json={"model": "m" * 513, "input": "hi"},
        )
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "invalid_model"

    def test_proxy_forwards_post_to_matching_worker(self):
        routes = [WorkerRoute(model_id="bark-small", worker_url="http://127.0.0.1:9001")]
        app = _gateway(routes)
        app.state.routes_state.workers[0].worker_nonce = "fixture-control"
        client = TestClient(app)

        with patch("muse.cli_impl.gateway.httpx.AsyncClient") as mock_client_cls:
            mock_client = MagicMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client.aclose = AsyncMock()

            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.headers = {"content-type": "application/json", ACCESS_HEADER: "private"}
            mock_response.aiter_raw = _RawResponse(
                [b'{"ok": true}'],
            ).aiter_raw

            stream_ctx = MagicMock()
            stream_ctx.__aenter__ = AsyncMock(return_value=mock_response)
            stream_ctx.__aexit__ = AsyncMock(return_value=None)
            mock_client.stream = MagicMock(return_value=stream_ctx)

            mock_client_cls.return_value = mock_client

            r = client.post(
                "/v1/audio/speech",
                headers={"Authorization": "Bearer fixture", "Cookie": "private=test", ACCESS_HEADER: "caller"},
                json={"input": "hi", "model": "bark-small"},
            )

        assert r.status_code == 200
        assert r.json() == {"ok": True}
        assert ACCESS_HEADER not in r.headers
        # The stream() call should have targeted the worker url
        call_kwargs = mock_client.stream.call_args.kwargs
        assert {b"authorization", b"cookie"}.isdisjoint(key.lower() for key, _ in call_kwargs["headers"])
        assert [v for k, v in call_kwargs["headers"] if k.lower() == ACCESS_HEADER.lower().encode()] == [
            access_token("fixture-control").encode()
        ]
        call_args = mock_client.stream.call_args.args
        target_url = call_args[1] if len(call_args) > 1 else call_kwargs.get("url")
        assert target_url == "http://127.0.0.1:9001/v1/audio/speech"

    def test_proxy_returns_404_openai_envelope_for_unknown_model(self):
        routes = [WorkerRoute(model_id="bark-small", worker_url="http://127.0.0.1:9001")]
        app = _gateway(routes)
        client = TestClient(app)

        r = client.post("/v1/audio/speech", json={
            "input": "hi", "model": "does-not-exist",
        })
        assert r.status_code == 404
        body = r.json()
        assert "error" in body
        assert "detail" not in body
        assert body["error"]["code"] == "model_not_found"
        assert "does-not-exist" in body["error"]["message"]

    def test_proxy_forwards_multipart_to_matching_worker(self):
        """Regression: extracting model from a multipart body must NOT
        consume the receive stream. Without `await request.body()`
        before `await request.form()`, _forward's later body() raises
        RuntimeError("Stream consumed") and the request fails as 500.

        Saw this live on v0.13.1 against /v1/audio/transcriptions.
        """
        routes = [WorkerRoute(model_id="whisper-tiny", worker_url="http://127.0.0.1:9099")]
        app = _gateway(routes)
        client = TestClient(app)

        captured_body = {}

        with patch("muse.cli_impl.gateway.httpx.AsyncClient") as mock_client_cls:
            mock_client = MagicMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client.aclose = AsyncMock()

            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.headers = {"content-type": "application/json"}
            mock_response.aiter_raw = _RawResponse(
                [b'{"text":"hello"}'],
            ).aiter_raw

            stream_ctx = MagicMock()
            stream_ctx.__aenter__ = AsyncMock(return_value=mock_response)
            stream_ctx.__aexit__ = AsyncMock(return_value=None)

            def _capture_stream(method, url, **kwargs):
                captured_body["body"] = kwargs.get("content")
                captured_body["url"] = url
                return stream_ctx

            mock_client.stream = MagicMock(side_effect=_capture_stream)
            mock_client_cls.return_value = mock_client

            r = client.post(
                "/v1/audio/transcriptions",
                files={"file": ("a.wav", b"FAKEWAV", "audio/wav")},
                data={"model": "whisper-tiny"},
            )

        # Must not be 500 or 400 - the multipart body must have been
        # parsed for routing AND forwarded with its bytes intact.
        assert r.status_code == 200, f"got {r.status_code}: {r.text}"
        assert r.json() == {"text": "hello"}
        assert captured_body["url"] == "http://127.0.0.1:9099/v1/audio/transcriptions"
        # The forwarded body must contain the multipart payload, not be empty
        forwarded = captured_body["body"]
        assert forwarded, "forwarded body is empty (stream was consumed before forward)"
        assert b"whisper-tiny" in forwarded
        assert b"FAKEWAV" in forwarded


    def test_proxy_returns_400_when_model_not_specified(self):
        """POST without a model field: 400 (client must provide routing info)."""
        routes = [WorkerRoute(model_id="bark-small", worker_url="http://127.0.0.1:9001")]
        app = _gateway(routes)
        client = TestClient(app)

        r = client.post("/v1/audio/speech", json={"input": "hi"})
        assert r.status_code == 400
        body = r.json()
        assert "error" in body
        assert body["error"]["code"] == "model_required"


class TestAggregation:
    def test_v1_models_aggregates_across_workers(self):
        routes = [
            WorkerRoute("bark-small", "http://127.0.0.1:9001"),
            WorkerRoute("sd-turbo", "http://127.0.0.1:9002"),
        ]
        app = _gateway(routes)
        client = TestClient(app)

        with patch("muse.cli_impl.gateway.httpx.AsyncClient") as mock_client_cls:
            def make_resp(data):
                r = MagicMock()
                r.status_code = 200
                r.json.return_value = {"object": "list", "data": data}
                return r

            responses_by_url = {
                "http://127.0.0.1:9001/v1/models": make_resp([
                    {"id": "bark-small", "modality": "audio/speech", "object": "model"},
                ]),
                "http://127.0.0.1:9002/v1/models": make_resp([
                    {"id": "sd-turbo", "modality": "image/generation", "object": "model"},
                ]),
            }

            async def fake_get(url, **kwargs):
                return responses_by_url[url]

            mock_client = MagicMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client.get = fake_get
            mock_client_cls.return_value = mock_client

            r = client.get("/v1/models")
        assert r.status_code == 200
        data = r.json()["data"]
        ids = {m["id"] for m in data}
        assert ids == {"bark-small", "sd-turbo"}

    def test_v1_models_skips_unreachable_workers(self):
        """If a worker is down, its models are omitted (not a 500)."""
        routes = [
            WorkerRoute("bark-small", "http://127.0.0.1:9001"),
            WorkerRoute("sd-turbo", "http://127.0.0.1:9999"),  # down
        ]
        app = _gateway(routes)
        client = TestClient(app)

        with patch("muse.cli_impl.gateway.httpx.AsyncClient") as mock_client_cls:
            r_ok = MagicMock(status_code=200)
            r_ok.json.return_value = {"object": "list", "data": [
                {"id": "bark-small", "modality": "audio/speech", "object": "model"},
            ]}

            async def fake_get(url, **kwargs):
                if "9001" in url:
                    return r_ok
                raise httpx.ConnectError("connection refused", request=None)

            mock_client = MagicMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client.get = fake_get
            mock_client_cls.return_value = mock_client

            r = client.get("/v1/models")
        assert r.status_code == 200
        ids = {m["id"] for m in r.json()["data"]}
        assert ids == {"bark-small"}

    def test_health_aggregates_worker_status(self):
        routes = [
            WorkerRoute("bark-small", "http://127.0.0.1:9001"),
            WorkerRoute("sd-turbo", "http://127.0.0.1:9002"),
        ]
        app = _gateway(routes)
        client = TestClient(app)

        with patch("muse.cli_impl.gateway.httpx.AsyncClient") as mock_client_cls:
            def make_resp(payload):
                r = MagicMock(status_code=200)
                r.json.return_value = payload
                return r

            responses = {
                "http://127.0.0.1:9001/health": make_resp({
                    "status": "ok", "modalities": ["audio/speech"], "models": ["bark-small"],
                }),
                "http://127.0.0.1:9002/health": make_resp({
                    "status": "ok", "modalities": ["image/generation"], "models": ["sd-turbo"],
                }),
            }

            async def fake_get(url, **kwargs):
                return responses[url]

            mock_client = MagicMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client.get = fake_get
            mock_client_cls.return_value = mock_client

            r = client.get("/health")
        body = r.json()
        assert body["status"] == "ok"
        assert set(body["modalities"]) == {"audio/speech", "image/generation"}
        assert set(body["models"]) == {"bark-small", "sd-turbo"}

    def test_v1_models_survives_worker_returning_non_json_body(self):
        """A worker that answers 200 with a non-JSON body (garbage, a
        truncated response, whatever) must degrade to "contributes
        nothing", not 500 the whole aggregated /v1/models for every
        client. Regression for the gather-blackout finding: r.json()
        raising json.JSONDecodeError (a ValueError) used to propagate
        past the httpx-only except and through a bare asyncio.gather.
        """
        routes = [
            WorkerRoute("bark-small", "http://127.0.0.1:9001"),
            WorkerRoute("sd-turbo", "http://127.0.0.1:9002"),
        ]
        app = _gateway(routes)
        client = TestClient(app)

        with patch("muse.cli_impl.gateway.httpx.AsyncClient") as mock_client_cls:
            r_ok = MagicMock(status_code=200)
            r_ok.json.return_value = {"object": "list", "data": [
                {"id": "bark-small", "modality": "audio/speech", "object": "model"},
            ]}
            r_bad = MagicMock(status_code=200)
            r_bad.json.side_effect = ValueError("Expecting value: line 1 column 1")

            async def fake_get(url, **kwargs):
                if "9001" in url:
                    return r_ok
                return r_bad

            mock_client = MagicMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client.get = fake_get
            mock_client_cls.return_value = mock_client

            r = client.get("/v1/models")

        assert r.status_code == 200
        ids = {m["id"] for m in r.json()["data"]}
        assert ids == {"bark-small"}

    def test_health_survives_worker_returning_non_json_body(self):
        """Mirror of the /v1/models regression above, for /health."""
        routes = [
            WorkerRoute("bark-small", "http://127.0.0.1:9001"),
            WorkerRoute("sd-turbo", "http://127.0.0.1:9002"),
        ]
        app = _gateway(routes)
        client = TestClient(app)

        with patch("muse.cli_impl.gateway.httpx.AsyncClient") as mock_client_cls:
            r_ok = MagicMock(status_code=200)
            r_ok.json.return_value = {
                "status": "ok", "modalities": ["audio/speech"], "models": ["bark-small"],
            }
            r_bad = MagicMock(status_code=200)
            r_bad.json.side_effect = ValueError("not json")

            async def fake_get(url, **kwargs):
                if "9001" in url:
                    return r_ok
                return r_bad

            mock_client = MagicMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client.get = fake_get
            mock_client_cls.return_value = mock_client

            r = client.get("/health")

        assert r.status_code == 200
        body = r.json()
        # One bad poll is not an outage: the monitor's verdict decides.
        assert body["status"] == "ok"
        assert "bark-small" in body["models"]
        assert "sd-turbo" not in body["models"]

    def test_health_degraded_when_any_worker_down(self):
        """Down = the monitor saw its threshold of failed checks (it is
        restarting the worker) or gave up on it."""
        from muse.cli_impl.supervisor import _FAILURE_THRESHOLD

        routes = [
            WorkerRoute("bark-small", "http://127.0.0.1:9001"),
            WorkerRoute("sd-turbo", "http://127.0.0.1:9002"),
        ]
        app = _gateway(routes)
        spec = next(
            w for w in app.state.routes_state.workers if w.port == 9002
        )
        spec.status = "unhealthy"
        spec.failure_count = _FAILURE_THRESHOLD
        client = TestClient(app)

        with patch("muse.cli_impl.gateway.httpx.AsyncClient") as mock_client_cls:
            r_ok = MagicMock(status_code=200)
            r_ok.json.return_value = {
                "status": "ok", "modalities": ["audio/speech"], "models": ["bark-small"],
            }

            async def fake_get(url, **kwargs):
                if "9001" in url:
                    return r_ok
                raise httpx.ConnectError("down", request=None)

            mock_client = MagicMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client.get = fake_get
            mock_client_cls.return_value = mock_client

            r = client.get("/health")
        body = r.json()
        assert body["status"] == "degraded"
        assert "sd-turbo" not in body["models"]


class TestStreaming:
    def test_sse_stream_is_relayed_chunk_by_chunk(self):
        """A `stream: true` response (text/event-stream) must pass through."""
        routes = [WorkerRoute("bark-small", "http://127.0.0.1:9001")]
        app = _gateway(routes)
        client = TestClient(app)

        chunks = [b"data: chunk1\n\n", b"data: chunk2\n\n", b"event: done\ndata: \n\n"]

        with patch("muse.cli_impl.gateway.httpx.AsyncClient") as mock_client_cls:
            mock_client = MagicMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client.aclose = AsyncMock()

            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.headers = {"content-type": "text/event-stream"}

            async def aiter_raw():
                for c in chunks:
                    yield c
            mock_response.aiter_raw = aiter_raw
            mock_response.aclose = AsyncMock()
            mock_response.aread = AsyncMock(return_value=b"".join(chunks))

            # stream() is an async context manager
            stream_ctx = MagicMock()
            stream_ctx.__aenter__ = AsyncMock(return_value=mock_response)
            stream_ctx.__aexit__ = AsyncMock(return_value=None)
            mock_client.stream = MagicMock(return_value=stream_ctx)

            mock_client_cls.return_value = mock_client

            r = client.post("/v1/audio/speech", json={
                "input": "hi", "model": "bark-small", "stream": True,
            })

        assert r.status_code == 200
        assert "text/event-stream" in r.headers.get("content-type", "")
        # All chunks received in order
        assert b"data: chunk1" in r.content
        assert b"data: chunk2" in r.content
        assert b"event: done" in r.content


class TestAsyncClientLifecycle:
    """v0.34.0 finding #9: gateway must close httpx.AsyncClient when
    stream open fails so file descriptors don't leak under flaky workers."""

    def test_stream_open_failure_aclose_client(self):
        """If client.stream(...).__aenter__ raises, AsyncClient.aclose
        MUST be awaited so the connection-pool slot is released."""
        import httpx

        routes = [WorkerRoute("bark-small", "http://127.0.0.1:9001")]
        app = _gateway(routes)
        client = TestClient(app, raise_server_exceptions=False)

        with patch("muse.cli_impl.gateway.httpx.AsyncClient") as mock_client_cls:
            mock_client = MagicMock()
            mock_client.aclose = AsyncMock()

            stream_ctx = MagicMock()
            stream_ctx.__aenter__ = AsyncMock(
                side_effect=httpx.ConnectError("worker died"),
            )
            stream_ctx.__aexit__ = AsyncMock(return_value=None)
            mock_client.stream = MagicMock(return_value=stream_ctx)
            mock_client_cls.return_value = mock_client

            r = client.post(
                "/v1/audio/speech",
                json={"input": "hi", "model": "bark-small"},
            )

            # Transport failures are normalized instead of surfacing a bare
            # FastAPI 500.
            assert r.status_code == 502
            assert r.json()["error"]["code"] == "worker_unavailable"
            # Critical: aclose must have been awaited exactly once so
            # the AsyncClient does not leak its connection pool.
            mock_client.aclose.assert_awaited_once()

    def test_stream_open_timeout_maps_504(self):
        routes = [WorkerRoute("bark-small", "http://127.0.0.1:9001")]
        app = _gateway(routes)
        client = TestClient(app, raise_server_exceptions=False)

        with patch("muse.cli_impl.gateway.httpx.AsyncClient") as mock_client_cls:
            mock_client = MagicMock()
            mock_client.aclose = AsyncMock()
            stream_ctx = MagicMock()
            stream_ctx.__aenter__ = AsyncMock(
                side_effect=httpx.ReadTimeout("worker stalled"),
            )
            mock_client.stream = MagicMock(return_value=stream_ctx)
            mock_client_cls.return_value = mock_client

            r = client.post(
                "/v1/audio/speech",
                json={"input": "hi", "model": "bark-small"},
            )

        assert r.status_code == 504
        assert r.json()["error"]["code"] == "worker_timeout"
        mock_client.aclose.assert_awaited_once()

    def test_cleanup_failure_does_not_mask_transport_error(self):
        routes = [WorkerRoute("bark-small", "http://127.0.0.1:9001")]
        app = _gateway(routes)
        client = TestClient(app, raise_server_exceptions=False)

        with patch("muse.cli_impl.gateway.httpx.AsyncClient") as mock_client_cls:
            mock_client = MagicMock()
            mock_client.aclose = AsyncMock(side_effect=RuntimeError("close failed"))
            stream_ctx = MagicMock()
            stream_ctx.__aenter__ = AsyncMock(
                side_effect=httpx.ConnectError("worker died"),
            )
            mock_client.stream = MagicMock(return_value=stream_ctx)
            mock_client_cls.return_value = mock_client

            r = client.post(
                "/v1/audio/speech",
                json={"input": "hi", "model": "bark-small"},
            )

        assert r.status_code == 502
        assert r.json()["error"]["code"] == "worker_unavailable"


class TestAdminMount:
    """Verify /v1/admin/* lands on the admin router with auth enforced."""

    def test_admin_path_without_token_returns_503(self, tmp_path, monkeypatch):
        from muse.core import config

        monkeypatch.delenv("MUSE_TOKEN", raising=False)
        monkeypatch.setenv("MUSE_CONFIG", str(tmp_path / "absent-config.yaml"))
        config.reset_config()
        try:
            app = _gateway([])
            client = TestClient(app, raise_server_exceptions=False)
            r = client.get("/v1/admin/jobs")
            assert r.status_code == 503
            # v0.47.4: bare OpenAI envelope, not the double-wrapped
            # {"detail": {"error": ...}} the default handler would produce.
            body = r.json()
            assert body["error"]["code"] == "admin_disabled"
            assert "detail" not in body
        finally:
            config.reset_config()

    def test_admin_path_with_token_passes_auth(self, monkeypatch):
        from muse.cli_impl.supervisor import (
            SupervisorState,
            clear_supervisor_state,
            set_supervisor_state,
        )
        monkeypatch.setenv("MUSE_TOKEN", "tok")
        clear_supervisor_state()
        set_supervisor_state(SupervisorState(workers=[], device="cpu"))
        try:
            app = _gateway([])
            client = TestClient(app, raise_server_exceptions=False)
            r = client.get(
                "/v1/admin/jobs",
                headers={"Authorization": "Bearer tok"},
            )
            assert r.status_code == 200
            assert "jobs" in r.json()
        finally:
            clear_supervisor_state()

    def test_admin_path_with_wrong_token_returns_403(self, monkeypatch):
        monkeypatch.setenv("MUSE_TOKEN", "tok")
        app = _gateway([])
        client = TestClient(app, raise_server_exceptions=False)
        r = client.get(
            "/v1/admin/jobs",
            headers={"Authorization": "Bearer wrong"},
        )
        assert r.status_code == 403

    def test_inference_proxy_still_works_after_admin_mount(self):
        """Regression: /v1/* with body['model'] still hits the proxy."""
        # Use the proxy with no actual workers; it should return 404
        # model_not_found, NOT some admin-route shadow.
        app = _gateway([])
        client = TestClient(app, raise_server_exceptions=False)
        r = client.post(
            "/v1/audio/speech",
            json={"input": "hi", "model": "ghost"},
        )
        assert r.status_code == 404
        body = r.json()
        # The proxy uses {"error": {...}} (not detail)
        assert body["error"]["code"] == "model_not_found"


@pytest.mark.asyncio
async def test_loopback_clients_share_trust_setup_but_no_request_state():
    from muse.cli_impl.gateway import _worker_client

    with patch("muse.cli_impl.gateway.httpx.AsyncClient", wraps=httpx.AsyncClient) as make:
        async with _worker_client(1.0) as first:
            first.cookies.set("private", "value")
        async with _worker_client(2.0) as second:
            assert not second.cookies
            assert first.is_closed

    first_call, second_call = make.call_args_list
    context = first_call.kwargs["verify"]
    assert context is second_call.kwargs["verify"]
    assert context.verify_mode == ssl.CERT_REQUIRED
    assert first_call.kwargs["trust_env"] is False


class TestAggregationTimeout:
    """/v1/models and /health build a per-worker httpx.AsyncClient to fan
    out GET requests. Before this fix that client's timeout was hardcoded
    to 5.0, ignoring build_gateway's own configurable timeout knob, so a
    >5s (but otherwise healthy) worker was silently dropped from both
    endpoints with no way for an operator to loosen it.
    """

    def test_v1_models_default_aggregation_timeout_is_5s(self):
        """Unchanged default: no aggregation_timeout given -> 5.0s, same
        as before this fix."""
        routes = [WorkerRoute("bark-small", "http://127.0.0.1:9001")]
        app = _gateway(routes)
        client = TestClient(app)

        with patch("muse.cli_impl.gateway.httpx.AsyncClient") as mock_client_cls:
            r_ok = MagicMock(status_code=200)
            r_ok.json.return_value = {"object": "list", "data": []}

            async def fake_get(url, **kwargs):
                return r_ok

            mock_client = MagicMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client.get = fake_get
            mock_client_cls.return_value = mock_client

            client.get("/v1/models")

        mock_client_cls.assert_called_once_with(timeout=5.0, trust_env=False, verify=ANY)

    def test_v1_models_uses_configured_aggregation_timeout(self):
        routes = [WorkerRoute("bark-small", "http://127.0.0.1:9001")]
        app = _gateway(routes, aggregation_timeout=12.5)
        client = TestClient(app)

        with patch("muse.cli_impl.gateway.httpx.AsyncClient") as mock_client_cls:
            r_ok = MagicMock(status_code=200)
            r_ok.json.return_value = {"object": "list", "data": []}

            async def fake_get(url, **kwargs):
                return r_ok

            mock_client = MagicMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client.get = fake_get
            mock_client_cls.return_value = mock_client

            client.get("/v1/models")

        mock_client_cls.assert_called_once_with(timeout=12.5, trust_env=False, verify=ANY)

    def test_health_uses_configured_aggregation_timeout(self):
        routes = [WorkerRoute("bark-small", "http://127.0.0.1:9001")]
        app = _gateway(routes, aggregation_timeout=12.5)
        client = TestClient(app)

        with patch("muse.cli_impl.gateway.httpx.AsyncClient") as mock_client_cls:
            r_ok = MagicMock(status_code=200)
            r_ok.json.return_value = {
                "status": "ok", "modalities": [], "models": [],
            }

            async def fake_get(url, **kwargs):
                return r_ok

            mock_client = MagicMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client.get = fake_get
            mock_client_cls.return_value = mock_client

            client.get("/health")

        mock_client_cls.assert_called_once_with(timeout=12.5, trust_env=False, verify=ANY)

    def test_aggregation_timeout_reads_config_when_not_passed(self, monkeypatch):
        """The `None` sentinel (build_gateway's default) resolves through
        muse.core.config, so MUSE_AGGREGATION_TIMEOUT_SECONDS works too."""
        monkeypatch.setenv("MUSE_AGGREGATION_TIMEOUT_SECONDS", "9.0")
        routes = [WorkerRoute("bark-small", "http://127.0.0.1:9001")]
        app = _gateway(routes)
        client = TestClient(app)

        with patch("muse.cli_impl.gateway.httpx.AsyncClient") as mock_client_cls:
            r_ok = MagicMock(status_code=200)
            r_ok.json.return_value = {"object": "list", "data": []}

            async def fake_get(url, **kwargs):
                return r_ok

            mock_client = MagicMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client.get = fake_get
            mock_client_cls.return_value = mock_client

            client.get("/v1/models")

        mock_client_cls.assert_called_once_with(timeout=9.0, trust_env=False, verify=ANY)


# ---------------------------------------------------------------------------
# _forward's single cleanup: release exactly once and first, then the
# upstream stream and client, on every success and failure path.
# ---------------------------------------------------------------------------


class _ForwardHarness:
    """Mock worker client whose close steps and release log into `events`."""

    def __init__(
        self,
        *,
        content_type: str = "application/json",
        chunks: list[bytes] | None = None,
        raise_after: BaseException | None = None,
        open_error: BaseException | None = None,
        aexit_error: BaseException | None = None,
        aclose_error: BaseException | None = None,
        release_error: BaseException | None = None,
    ) -> None:
        self.events: list[str] = []
        chunks = [b'{"ok": true}'] if chunks is None else chunks

        def aiter_raw(*, chunk_size=None):
            async def gen():
                for chunk in chunks:
                    yield chunk
                if raise_after is not None:
                    raise raise_after
            return gen()

        response = MagicMock()
        response.status_code = 200
        response.headers = {"content-type": content_type}
        response.aiter_raw = aiter_raw

        def logged(name, error):
            async def step(*_args):
                self.events.append(name)
                if error is not None:
                    raise error
            return step

        self.stream_ctx = MagicMock()
        if open_error is not None:
            self.stream_ctx.__aenter__ = AsyncMock(side_effect=open_error)
        else:
            self.stream_ctx.__aenter__ = AsyncMock(return_value=response)
        self.stream_ctx.__aexit__ = AsyncMock(side_effect=logged("aexit", aexit_error))
        self.client = MagicMock()
        self.client.stream.return_value = self.stream_ctx
        self.client.aclose = AsyncMock(side_effect=logged("aclose", aclose_error))
        self._release_error = release_error

        self.request = MagicMock()
        self.request.body = AsyncMock(return_value=b"")
        self.request.headers = {}
        self.request.method = "POST"
        self.request.query_params = {}

    def release(self) -> None:
        self.events.append("release")
        if self._release_error is not None:
            raise self._release_error

    async def forward(self, **kwargs):
        from muse.cli_impl.gateway import _forward

        kwargs.setdefault("release", self.release)
        with patch(
            "muse.cli_impl.gateway.httpx.AsyncClient", return_value=self.client,
        ):
            return await _forward(
                self.request, "http://127.0.0.1:9001/x", 1.0, **kwargs,
            )


async def _drive_asgi(response) -> list[dict]:
    sent: list[dict] = []

    async def receive():
        await asyncio.Event().wait()

    async def send(message):
        sent.append(message)

    await response(
        {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
         "method": "POST", "path": "/x", "headers": []},
        receive, send,
    )
    return sent


class TestForwardCleanup:
    async def test_buffered_releases_before_closing_upstream(self):
        h = _ForwardHarness()
        response = await h.forward()
        assert response.status_code == 200
        assert response.body == b'{"ok": true}'
        assert h.events == ["release", "aexit", "aclose"]

    async def test_buffered_response_survives_raising_close_steps(self):
        h = _ForwardHarness(
            aexit_error=RuntimeError("aexit"), aclose_error=RuntimeError("aclose"),
        )
        response = await h.forward()
        assert response.status_code == 200
        assert h.events == ["release", "aexit", "aclose"]

    async def test_raising_release_still_closes_upstream(self):
        h = _ForwardHarness(release_error=RuntimeError("director down"))
        response = await h.forward()
        assert response.status_code == 200
        assert h.events == ["release", "aexit", "aclose"]

    @pytest.mark.parametrize("error", [
        httpx.ReadError("worker died mid-body"), asyncio.CancelledError(),
    ])
    async def test_prefetch_failure_cleans_up_once_and_reraises(self, error):
        h = _ForwardHarness(raise_after=error)
        with pytest.raises(type(error)):
            await h.forward()
        assert h.events == ["release", "aexit", "aclose"]

    async def test_sse_full_lifecycle_releases_once_after_last_chunk(self):
        h = _ForwardHarness(
            content_type="text/event-stream",
            chunks=[b"data: 1\n\n", b"data: 2\n\n"],
        )
        response = await h.forward()
        assert h.events == []  # nothing released while the stream is open
        sent = await _drive_asgi(response)
        body = b"".join(
            m.get("body", b"") for m in sent if m["type"] == "http.response.body"
        )
        assert body == b"data: 1\n\ndata: 2\n\n"
        # The relay finally and the outer response lifecycle both ran the
        # cleanup; it acted once.
        assert h.events == ["release", "aexit", "aclose"]

    async def test_sse_relay_error_releases_once(self):
        h = _ForwardHarness(
            content_type="text/event-stream",
            chunks=[b"data: 1\n\n"],
            raise_after=httpx.ReadError("worker died"),
        )
        response = await h.forward()
        with pytest.raises(httpx.ReadError):
            await _drive_asgi(response)
        assert h.events == ["release", "aexit", "aclose"]

    @pytest.mark.parametrize("error", [
        httpx.ConnectError("refused"), httpx.ConnectTimeout("slow"),
    ])
    async def test_open_failure_releases_and_reraises_unchanged(self, error):
        """Connect errors surface unchanged, before any response, after the
        slot is released."""
        h = _ForwardHarness(open_error=error)
        with pytest.raises(type(error)) as info:
            await h.forward()
        assert info.value is error
        assert h.events == ["release", "aclose"]  # stream never entered: no __aexit__


@pytest.mark.asyncio
async def test_upload_reservations_release_on_capacity_timeout_and_cancellation():
    entered = asyncio.Event()
    hold = asyncio.Event()
    sent = []
    scope = {"type": "http", "method": "POST", "path": "/", "headers": []}

    async def downstream(scope, receive, send):
        assert (await receive())["body"] == b"abcd"
        entered.set()
        await hold.wait()

    async def body():
        return {"type": "http.request", "body": b"abcd"}

    async def send(message):
        sent.append(message)

    limiter = RequestBodyLimitMiddleware(downstream, limit=6, budget=6, timeout=0.2)
    first = asyncio.create_task(limiter(scope, body, send))
    await asyncio.wait_for(entered.wait(), 2)
    await limiter(scope, body, send)
    assert sent[0]["status"] == 503
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    assert limiter.used == 0

    async def stalled():
        if limiter.used == 0:
            return {"type": "http.request", "body": b"a", "more_body": True}
        await hold.wait()
    sent.clear()
    await limiter(scope, stalled, send)
    assert sent[0]["status"] == 408 and limiter.used == 0


@pytest.mark.asyncio
async def test_auth_rejection_precedes_first_body_read(monkeypatch):
    from muse.core import config

    monkeypatch.setenv("MUSE_ANONYMOUS_SCOPE", "none")
    monkeypatch.setenv("MUSE_TOKEN", "fixture")
    config.reset_config()
    app = _gateway([])
    scope = {"type": "http", "asgi": {"version": "3.0"}, "method": "PATCH",
             "path": "/v1/audio/speech/voices/sample", "query_string": b"",
             "scheme": "http", "client": ("192.0.2.1", 1234), "headers": []}
    send = AsyncMock()
    await app(scope, AsyncMock(side_effect=AssertionError("body read before authentication")), send)
    assert send.await_args_list[0].args[0]["status"] == 401


@pytest.mark.asyncio
async def test_default_worker_timeout_has_unbounded_read_and_accepts_numeric_override():
    from muse.cli_impl.gateway import _DEFAULT_WORKER_TIMEOUT, _worker_client

    default_app = _gateway([])
    assert default_app.state.timeout == _DEFAULT_WORKER_TIMEOUT
    assert default_app.state.timeout.connect == 10.0
    assert default_app.state.timeout.read is None
    assert default_app.state.timeout.write == 60.0
    assert default_app.state.timeout.pool is None

    override_app = _gateway([], timeout=12.5)
    assert override_app.state.timeout == 12.5

    with patch("muse.cli_impl.gateway.httpx.AsyncClient", wraps=httpx.AsyncClient) as make:
        async with _worker_client(default_app.state.timeout):
            pass
        async with _worker_client(override_app.state.timeout):
            pass

    assert make.call_args_list[0].kwargs["timeout"] == _DEFAULT_WORKER_TIMEOUT
    assert make.call_args_list[1].kwargs["timeout"] == 12.5
