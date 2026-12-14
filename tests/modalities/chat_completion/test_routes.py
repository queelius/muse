"""Tests for /v1/chat/completions (streaming + non-streaming).

Uses a FakeModel that implements ChatModel Protocol. No llama-cpp deps.
"""
import json
from typing import Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from muse.core.registry import ModalityRegistry
from muse.core.server import create_app
from muse.core.sse import iter_sse_events
from muse.modalities.chat_completion.routes import build_router


def chat_choice(*, index=0, message, finish_reason=None):
    return {"index": index, "message": message, "finish_reason": finish_reason}


def chat_result(*, id, model_id, created, choices, usage=None):
    out = {"id": id, "object": "chat.completion", "created": created,
           "model": model_id, "choices": choices}
    if usage is not None:
        out["usage"] = usage
    return out


def chat_chunk(*, id, model_id, created, choice_index=0, delta, finish_reason=None):
    return {"id": id, "object": "chat.completion.chunk", "created": created,
            "model": model_id,
            "choices": [{"index": choice_index, "delta": delta,
                         "finish_reason": finish_reason}]}


class _FakeChatModel:
    model_id = "fake-chat"

    def chat(self, messages, **kwargs):
        return chat_result(
            id="chatcmpl-fake-1",
            model_id=self.model_id,
            created=1_700_000_000,
            choices=[chat_choice(
                index=0,
                message={"role": "assistant", "content": "hi"},
                finish_reason="stop",
            )],
            usage={"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5},
        )

    def chat_stream(self, messages, **kwargs):
        yield chat_chunk(
            id="chatcmpl-fake-2", model_id=self.model_id, created=0,
            choice_index=0, delta={"role": "assistant"}, finish_reason=None,
        )
        yield chat_chunk(
            id="chatcmpl-fake-2", model_id=self.model_id, created=0,
            choice_index=0, delta={"content": "hi"}, finish_reason=None,
        )
        yield chat_chunk(
            id="chatcmpl-fake-2", model_id=self.model_id, created=0,
            choice_index=0, delta={}, finish_reason="stop",
        )


@pytest.fixture
def client():
    reg = ModalityRegistry()
    reg.register("chat/completion", _FakeChatModel())
    app = create_app(registry=reg, routers={"chat/completion": build_router(reg)})
    return TestClient(app)


def test_non_streaming_returns_openai_shape(client):
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "fake-chat",
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == "fake-chat"
    assert body["choices"][0]["message"]["content"] == "hi"
    assert body["usage"]["total_tokens"] == 5


def test_streaming_returns_sse(client):
    with client.stream(
        "POST", "/v1/chat/completions",
        json={
            "model": "fake-chat",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        },
    ) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        body = r.read().decode()
    payloads = [
        data for event_type, data in iter_sse_events(body.splitlines())
        if event_type is None
    ]
    assert payloads[-1] == "[DONE]"
    parsed = [json.loads(p) for p in payloads[:-1]]
    assert len(parsed) == 3
    assert parsed[0]["choices"][0]["delta"]["role"] == "assistant"
    assert parsed[1]["choices"][0]["delta"]["content"] == "hi"
    assert parsed[2]["choices"][0]["finish_reason"] == "stop"


def test_streaming_backend_error_emits_sse_error_event():
    """When chat_stream raises mid-stream, the route emits an SSE
    `event: error` carrying the OpenAI error envelope, followed by
    [DONE]. The earlier behavior was to swallow the exception and emit
    only [DONE], indistinguishable from a clean empty completion.
    """
    reg = ModalityRegistry()

    class _BoomModel:
        model_id = "boom"

        def chat(self, messages, **kwargs):
            raise NotImplementedError

        def chat_stream(self, messages, **kwargs):
            yield chat_chunk(
                id="x", model_id=self.model_id, created=0,
                choice_index=0, delta={"role": "assistant"}, finish_reason=None,
            )
            raise RuntimeError("backend exploded")

    reg.register("chat/completion", _BoomModel())
    app = create_app(registry=reg, routers={"chat/completion": build_router(reg)})
    client = TestClient(app)

    with client.stream(
        "POST", "/v1/chat/completions",
        json={
            "model": "boom",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        },
    ) as r:
        assert r.status_code == 200
        body = r.read().decode()

    events = list(iter_sse_events(body.splitlines()))

    # Expected sequence: at least one normal data chunk, then an error
    # event, then [DONE].
    assert events[-1] == (None, "[DONE]"), f"final event was {events[-1]!r}"
    error_events = [e for e in events if e[0] == "error"]
    assert len(error_events) == 1, f"expected one error event, got {events}"
    payload = json.loads(error_events[0][1])
    assert payload["error"]["code"] == "internal_error"
    assert "backend exploded" not in payload["error"]["message"]
    assert "see server logs" in payload["error"]["message"]
    assert payload["error"]["type"] == "server_error"


def test_unknown_model_returns_404_with_openai_envelope(client):
    r = client.post(
        "/v1/chat/completions",
        json={"model": "nonexistent", "messages": [{"role": "user", "content": "x"}]},
    )
    assert r.status_code == 404
    body = r.json()
    assert "error" in body
    assert body["error"]["code"] == "model_not_found"


def test_empty_messages_returns_422(client):
    r = client.post(
        "/v1/chat/completions",
        json={"model": "fake-chat", "messages": []},
    )
    assert r.status_code == 422


@pytest.mark.parametrize("field,value", [
    ("max_tokens", 0),
    ("max_tokens", 32_769),
    ("temperature", 2.1),
    ("top_p", 1.1),
    ("top_logprobs", 21),
])
def test_generation_controls_are_bounded(client, field, value):
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "fake-chat",
            "messages": [{"role": "user", "content": "hi"}],
            field: value,
        },
    )
    assert r.status_code == 422


@pytest.mark.parametrize("field", ["max_completion_tokens", "n_predict", "n_probs"])
def test_token_limit_aliases_are_bounded(client, field):
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "fake-chat",
            "messages": [{"role": "user", "content": "hi"}],
            field: 1_000_000,
        },
    )
    assert r.status_code == 422


def test_extra_body_is_rejected_with_400_naming_it(client):
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "fake-chat",
            "messages": [{"role": "user", "content": "hi"}],
            "extra_body": {"top_k": 40},
        },
    )
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "unsupported_parameter"
    assert "extra_body" in r.json()["error"]["message"]


def test_two_token_limits_are_rejected(client):
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "fake-chat",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 10, "n_predict": 20,
        },
    )
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "conflicting_parameters"
    assert "max_tokens" in r.json()["error"]["message"]
    assert "n_predict" in r.json()["error"]["message"]


def test_default_model_used_when_model_omitted(client):
    r = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hi"}]},
    )
    assert r.status_code == 200
    assert r.json()["model"] == "fake-chat"


def test_tools_passthrough_to_backend():
    """Backend's chat() gets tools kwarg when client sends one."""
    reg = ModalityRegistry()
    seen = {}

    class _Capturing:
        model_id = "cap"

        def chat(self, messages, **kwargs):
            seen.update(kwargs)
            return chat_result(
                id="x", model_id=self.model_id, created=0,
                choices=[chat_choice(index=0, message={"role": "assistant", "content": ""}, finish_reason="stop")],
                usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            )

        def chat_stream(self, messages, **kwargs):
            return iter([])

    reg.register("chat/completion", _Capturing())
    app = create_app(registry=reg, routers={"chat/completion": build_router(reg)})
    client = TestClient(app)
    tools = [{"type": "function", "function": {
        "name": "get_weather", "parameters": {"type": "object"},
    }}]
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "cap",
            "messages": [{"role": "user", "content": "weather?"}],
            "tools": tools,
            "tool_choice": "auto",
            "temperature": 0.2,
        },
    )
    assert r.status_code == 200
    assert seen["tools"] == tools
    assert seen["tool_choice"] == "auto"
    assert seen["temperature"] == 0.2


def test_grammar_and_cache_prompt_passthrough_to_backend():
    """POST /v1/chat/completions forwards raw GBNF grammar and cache_prompt."""
    reg = ModalityRegistry()
    seen = {}

    class _Capturing:
        model_id = "cap-gbnf"

        def chat(self, messages, **kwargs):
            seen.update(kwargs)
            return chat_result(
                id="x", model_id=self.model_id, created=0,
                choices=[chat_choice(
                    index=0,
                    message={"role": "assistant", "content": "yes"},
                    finish_reason="stop",
                )],
                usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            )

        def chat_stream(self, messages, **kwargs):
            return iter([])

    reg.register("chat/completion", _Capturing())
    app = create_app(registry=reg, routers={"chat/completion": build_router(reg)})
    client = TestClient(app)
    gbnf = 'root ::= "yes" | "no"'
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "cap-gbnf",
            "messages": [{"role": "user", "content": "answer?"}],
            "grammar": gbnf,
            "cache_prompt": False,
        },
    )
    assert r.status_code == 200
    assert seen["grammar"] == gbnf
    assert seen["cache_prompt"] is False


# Fields the old allowlists dropped silently. Each now reaches the backend
# unchanged (llama-server validates them itself).
_FORWARDED = {
    "top_k": 40,
    "min_p": 0.05,
    "chat_template_kwargs": {"enable_thinking": False},
    "reasoning_format": "none",
    "frequency_penalty": 0.5,
    "presence_penalty": 0.25,
    "repeat_penalty": 1.1,
    "logit_bias": {"15": -100},
    "n": 1,
    "stream_options": {"include_usage": True},
    "response_format": {"type": "json_object"},
    "parallel_tool_calls": False,
    "max_completion_tokens": 64,
    "n_probs": 3,
    "some_future_field": {"x": 1},
}


def _capturing_model(**attrs):
    seen: dict = {}

    class _Capturing:
        model_id = "cap"

        def chat(self, messages, **fields):
            seen.update(fields)
            return chat_result(
                id="x", model_id="upstream-name", created=0,
                choices=[chat_choice(message={"role": "assistant", "content": ""},
                                     finish_reason="stop")],
            )

        def chat_stream(self, messages, **fields):
            seen.update(fields)
            yield chat_chunk(id="x", model_id="upstream-name", created=0,
                             delta={"content": "a"})
            yield {"id": "x", "choices": [], "usage": {"total_tokens": 3},
                   "timings": {"predicted_ms": 1.0}}

    for key, value in attrs.items():
        setattr(_Capturing, key, value)
    return _Capturing(), seen


@pytest.mark.parametrize("field, value", sorted(_FORWARDED.items()))
def test_formerly_dropped_fields_are_forwarded_unchanged(field, value):
    model, seen = _capturing_model()
    r = _client_for(model).post("/v1/chat/completions", json={
        "model": "cap", "messages": [{"role": "user", "content": "hi"}], field: value,
    })
    assert r.status_code == 200, r.text
    assert seen == {field: value}


def test_null_field_counts_as_absent():
    model, seen = _capturing_model()
    r = _client_for(model).post("/v1/chat/completions", json={
        "model": "cap", "messages": [{"role": "user", "content": "hi"}],
        "temperature": None, "tools": None,
    })
    assert r.status_code == 200
    assert seen == {}


def test_response_passes_through_with_catalog_model_and_no_invented_usage():
    model, _ = _capturing_model()
    body = _client_for(model).post("/v1/chat/completions", json={
        "model": "cap", "messages": [{"role": "user", "content": "hi"}],
    }).json()
    assert body["model"] == "cap"
    assert "usage" not in body


def test_stream_passes_usage_chunk_through():
    model, _ = _capturing_model()
    with _client_for(model).stream("POST", "/v1/chat/completions", json={
        "model": "cap", "messages": [{"role": "user", "content": "hi"}],
        "stream": True, "stream_options": {"include_usage": True},
    }) as r:
        body = r.read().decode()
    payloads = [d for e, d in iter_sse_events(body.splitlines()) if e is None]
    assert payloads[-1] == "[DONE]"
    chunks = [json.loads(p) for p in payloads[:-1]]
    assert all(c["model"] == "cap" for c in chunks)
    assert chunks[-1]["usage"] == {"total_tokens": 3}
    assert chunks[-1]["timings"] == {"predicted_ms": 1.0}


def test_backend_without_a_field_rejects_it_with_400():
    model, seen = _capturing_model(request_fields=frozenset({"max_tokens", "temperature"}))
    r = _client_for(model).post("/v1/chat/completions", json={
        "model": "cap", "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0.5, "top_k": 40, "tools": [{"type": "function"}],
    })
    assert r.status_code == 400
    error = r.json()["error"]
    assert error["code"] == "unsupported_parameter"
    assert "top_k" in error["message"] and "tools" in error["message"]
    assert seen == {}


def test_backend_refusal_is_relayed():
    from muse.modalities.chat_completion.protocol import BackendRequestError

    class _Refusing:
        model_id = "refuse"

        def chat(self, messages, **fields):
            raise BackendRequestError(400, "Only one completion choice is allowed")

        def chat_stream(self, messages, **fields):
            raise BackendRequestError(400, "Only one completion choice is allowed")
            yield  # pragma: no cover

    client = _client_for(_Refusing())
    r = client.post("/v1/chat/completions", json={
        "model": "refuse", "messages": [{"role": "user", "content": "hi"}], "top_k": 0,
    })
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "backend_rejected"
    assert "Only one completion choice" in r.json()["error"]["message"]

    with client.stream("POST", "/v1/chat/completions", json={
        "model": "refuse", "messages": [{"role": "user", "content": "hi"}],
        "top_k": 0, "stream": True,
    }) as resp:
        body = resp.read().decode()
    errors = [d for e, d in iter_sse_events(body.splitlines()) if e == "error"]
    payload = json.loads(errors[0])
    assert payload["error"]["code"] == "backend_rejected"
    assert "Only one completion choice" in payload["error"]["message"]


def _client_for(model):
    reg = ModalityRegistry()
    reg.register("chat/completion", model)
    app = create_app(registry=reg, routers={"chat/completion": build_router(reg)})
    return TestClient(app)


# H2 regression guards: _inference_lock must be held around backend calls.

def test_non_streaming_chat_called_under_inference_lock():
    """Non-streaming model.chat() must execute while _inference_lock is held.

    A backend that asserts self._inference_lock.locked() during chat() lets us
    verify the route holds the lock across the blocking call (H2 fix).
    """
    import threading

    class _LockAssertingModel:
        model_id = "lock-chat"

        def __init__(self):
            self._inference_lock = threading.Lock()
            self.lock_was_held = False

        def chat(self, messages, **kwargs):
            self.lock_was_held = self._inference_lock.locked()
            return chat_result(
                id="x", model_id=self.model_id, created=0,
                choices=[chat_choice(
                    index=0,
                    message={"role": "assistant", "content": "ok"},
                    finish_reason="stop",
                )],
                usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            )

        def chat_stream(self, messages, **kwargs):
            return iter([])

    model = _LockAssertingModel()
    reg = ModalityRegistry()
    reg.register("chat/completion", model)
    app = create_app(registry=reg, routers={"chat/completion": build_router(reg)})
    client = TestClient(app)
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "lock-chat",
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert r.status_code == 200, r.text
    assert model.lock_was_held, (
        "model.chat() was called without holding _inference_lock"
    )


def test_streaming_chat_lock_released_after_stream_completes():
    """_inference_lock must be released after the stream completes.

    The producer thread acquires the lock for the whole stream; the event
    generator drains the queue. After the HTTP response is consumed, the
    lock must be free again (H2 fix for streaming path).
    """
    import threading
    import time

    class _StreamingLockModel:
        model_id = "lock-stream"

        def __init__(self):
            self._inference_lock = threading.Lock()

        def chat(self, messages, **kwargs):
            raise NotImplementedError

        def chat_stream(self, messages, **kwargs):
            # Verify the lock is held while streaming.
            assert self._inference_lock.locked(), (
                "lock should be held during chat_stream iteration"
            )
            yield chat_chunk(
                id="s", model_id=self.model_id, created=0,
                choice_index=0, delta={"content": "hi"}, finish_reason=None,
            )
            yield chat_chunk(
                id="s", model_id=self.model_id, created=0,
                choice_index=0, delta={}, finish_reason="stop",
            )

    model = _StreamingLockModel()
    reg = ModalityRegistry()
    reg.register("chat/completion", model)
    app = create_app(registry=reg, routers={"chat/completion": build_router(reg)})
    client = TestClient(app)

    with client.stream(
        "POST", "/v1/chat/completions",
        json={
            "model": "lock-stream",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        },
    ) as r:
        assert r.status_code == 200
        r.read()

    # Give the producer thread a moment to finish and release the lock.
    deadline = time.time() + 2.0
    while model._inference_lock.locked() and time.time() < deadline:
        time.sleep(0.01)

    assert not model._inference_lock.locked(), (
        "_inference_lock was not released after streaming completed"
    )


def test_streaming_lock_released_after_chat_stream_raises():
    """H2+H6 composition: when chat_stream raises mid-stream, the
    _inference_lock must still be released (H2) AND the error must
    surface as an SSE error event (H6 interaction with the route layer).
    """
    import threading
    import time

    class _ExplodingStreamModel:
        model_id = "exploding"

        def __init__(self):
            self._inference_lock = threading.Lock()

        def chat(self, messages, **kwargs):
            raise NotImplementedError

        def chat_stream(self, messages, **kwargs):
            yield chat_chunk(
                id="e", model_id=self.model_id, created=0,
                choice_index=0, delta={"content": "partial"}, finish_reason=None,
            )
            raise RuntimeError("mid-stream kaboom")

    model = _ExplodingStreamModel()
    reg = ModalityRegistry()
    reg.register("chat/completion", model)
    app = create_app(registry=reg, routers={"chat/completion": build_router(reg)})
    client = TestClient(app)

    with client.stream(
        "POST", "/v1/chat/completions",
        json={
            "model": "exploding",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        },
    ) as r:
        assert r.status_code == 200
        body = r.read().decode()

    # Error must surface as SSE error event (not silent truncation).
    assert "mid-stream kaboom" in body or "internal" in body

    # Lock must be released after the stream (H2 must compose with H6).
    deadline = time.time() + 2.0
    while model._inference_lock.locked() and time.time() < deadline:
        time.sleep(0.01)
    assert not model._inference_lock.locked(), (
        "_inference_lock was not released after chat_stream raised"
    )


@pytest.mark.asyncio
async def test_cancelled_stream_stops_waiting_for_inference_lock():
    """A disconnected queued stream must not become a ghost generation."""
    import asyncio
    import threading
    from muse.modalities.chat_completion.routes import ChatCompletionRequest

    class _LockWaitingModel:
        model_id = "lock-waiting-chat"

        def __init__(self):
            self._inference_lock = threading.Lock()
            self.called = threading.Event()

        def chat(self, messages, **kwargs):
            raise NotImplementedError

        def chat_stream(self, messages, **kwargs):
            self.called.set()
            yield chat_chunk(
                id="never", model_id=self.model_id, created=0,
                choice_index=0, delta={"content": "late"},
                finish_reason=None,
            )

    model = _LockWaitingModel()
    reg = ModalityRegistry()
    reg.register("chat/completion", model)
    endpoint = next(
        route.endpoint
        for route in build_router(reg).routes
        if route.path == "/v1/chat/completions"
    )

    model._inference_lock.acquire()
    try:
        response = await endpoint(ChatCompletionRequest(
            model=model.model_id,
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
        ))
        pending = asyncio.create_task(response.body_iterator.__anext__())
        await asyncio.sleep(0.15)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        await asyncio.sleep(0.15)

        assert not model.called.is_set()
        assert model._inference_lock.locked()
    finally:
        model._inference_lock.release()


@pytest.mark.asyncio
async def test_disconnect_before_first_event_releases_inference_lock():
    """C1 regression: a client that disconnects while the response start is
    still being sent must not leave the producer holding the model lock.

    The ASGI driver below delivers the request body, then `http.disconnect`
    straight away, and its `send` yields (as the worker's HTTP middleware
    memory stream does). sse_starlette cancels the response before the event
    generator ever runs, so any cleanup living only in that generator's
    `finally` never fires.
    """
    import asyncio
    import threading
    import time

    stop = threading.Event()

    class _EndlessStreamModel:
        model_id = "endless-chat"

        def __init__(self):
            self._inference_lock = threading.Lock()

        def chat(self, messages, **kwargs):
            raise NotImplementedError

        def chat_stream(self, messages, **kwargs):
            while not stop.is_set():
                yield chat_chunk(
                    id="e", model_id=self.model_id, created=0,
                    choice_index=0, delta={"content": "x"},
                    finish_reason=None,
                )

    model = _EndlessStreamModel()
    reg = ModalityRegistry()
    reg.register("chat/completion", model)
    app = create_app(registry=reg, routers={"chat/completion": build_router(reg)})

    body = json.dumps({
        "model": model.model_id,
        "messages": [{"role": "user", "content": "hi"}],
        "stream": True,
    }).encode()
    delivered = False

    async def receive():
        nonlocal delivered
        if not delivered:
            delivered = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message):
        await asyncio.sleep(0.01)

    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
        "method": "POST", "scheme": "http", "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions", "root_path": "", "query_string": b"",
        "headers": [(b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode())],
        "client": ("test", 1), "server": ("test", 80),
    }
    try:
        await asyncio.wait_for(app(scope, receive, send), timeout=5)
        deadline = time.monotonic() + 1.0
        while model._inference_lock.locked() and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        assert not model._inference_lock.locked(), (
            "producer kept the inference lock after an early disconnect"
        )
    finally:
        stop.set()


@pytest.mark.parametrize("disconnect_after", [1, 2])
@pytest.mark.asyncio
async def test_disconnect_after_first_events_releases_inference_lock(disconnect_after):
    """Disconnect after the first body chunk(s) while `send` is still in
    progress: the lock must be released within ~1 s without gc.collect()."""
    import asyncio
    import gc
    import threading
    import time

    stop = threading.Event()

    class _EndlessStreamModel:
        model_id = "endless-chat"

        def __init__(self):
            self._inference_lock = threading.Lock()

        def chat(self, messages, **kwargs):
            raise NotImplementedError

        def chat_stream(self, messages, **kwargs):
            while not stop.is_set():
                time.sleep(0.001)
                yield chat_chunk(
                    id="e", model_id=self.model_id, created=0,
                    choice_index=0, delta={"content": "x"}, finish_reason=None,
                )

    model = _EndlessStreamModel()
    reg = ModalityRegistry()
    reg.register("chat/completion", model)
    app = create_app(registry=reg, routers={"chat/completion": build_router(reg)})
    body = json.dumps({
        "model": model.model_id,
        "messages": [{"role": "user", "content": "hi"}], "stream": True,
    }).encode()
    gone = asyncio.Event()
    delivered = False
    sent = 0

    async def receive():
        nonlocal delivered
        if not delivered:
            delivered = True
            return {"type": "http.request", "body": body, "more_body": False}
        await gone.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        nonlocal sent
        if message["type"] == "http.response.body" and message.get("body"):
            sent += 1
            if sent >= disconnect_after:
                gone.set()
        await asyncio.sleep(0.05)

    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
        "method": "POST", "scheme": "http", "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions", "root_path": "", "query_string": b"",
        "headers": [(b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode())],
        "client": ("test", 1), "server": ("test", 80),
    }
    gc.disable()
    try:
        await asyncio.wait_for(app(scope, receive, send), timeout=5)
        deadline = time.monotonic() + 1.0
        while model._inference_lock.locked() and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        assert not model._inference_lock.locked(), (
            "producer kept the inference lock after a mid-stream disconnect"
        )
    finally:
        gc.enable()
        stop.set()


@pytest.mark.parametrize("field, value", [
    ("id_slot", 0), ("lora", [{"id": 0, "scale": 1.0}]), ("n", 4), ("n_cmpl", 4),
])
def test_server_control_fields_are_refused(client, field, value):
    r = client.post("/v1/chat/completions", json={
        "model": "fake-chat", "messages": [{"role": "user", "content": "hi"}], field: value,
    })
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "unsupported_parameter"
    assert field in r.json()["error"]["message"]
