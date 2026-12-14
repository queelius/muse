"""Tests for POST /v1/completions and POST /completion (raw prompts)."""
from __future__ import annotations

import json
import threading
import time

import pytest
from fastapi.testclient import TestClient

from muse.core.registry import ModalityRegistry
from muse.core.server import create_app
from muse.core.sse import iter_sse_events
from muse.modalities.chat_completion import DISCOVERY, MODEL_OPTIONAL_PATHS
from muse.modalities.chat_completion.protocol import BackendRequestError
from muse.modalities.chat_completion.routes import build_router


_OPENAI_RESULT = {
    "id": "cmpl-1",
    "object": "text_completion",
    "created": 1_700_000_000,
    "model": "/models/upstream.gguf",
    "choices": [{"text": " world", "index": 0, "logprobs": None, "finish_reason": "length"}],
    "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
    "system_fingerprint": "b12728-upstream",
}
_NATIVE_RESULT = {
    "content": "hello back",
    "stop": True,
    "stopped_eos": False,
    "stopped_limit": True,
    "tokens_evaluated": 5,
    "tokens_predicted": 2,
    "timings": {"prompt_n": 5, "predicted_n": 2},
    "model": "/models/upstream.gguf",
}


class _FakeCompletionModel:
    """Backend returning llama-server's objects, like LlamaServerModel."""
    model_id = "fake-llama"

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def chat(self, messages, **kwargs):
        raise NotImplementedError

    def chat_stream(self, messages, **kwargs):
        return iter([])

    def complete(self, prompt, *, native=False, **fields):
        self.calls.append((prompt, native, fields))
        return dict(_NATIVE_RESULT if native else _OPENAI_RESULT)

    def complete_stream(self, prompt, *, native=False, **fields):
        self.calls.append((prompt, native, fields))
        if native:
            yield {"content": "hello", "stop": False}
            yield {"content": " back", "stop": True, "stopped_eos": True,
                   "tokens_predicted": 2, "timings": {"predicted_n": 2}}
        else:
            yield {"id": "c", "object": "text_completion", "model": "x",
                   "choices": [{"text": " wor", "index": 0, "finish_reason": None}]}
            yield {"id": "c", "object": "text_completion", "model": "x",
                   "choices": [{"text": "ld", "index": 0, "finish_reason": "stop"}]}


class _ChatOnlyModel:
    """Model without complete() / complete_stream() (e.g. VLM)."""
    model_id = "vlm-only"

    def chat(self, messages, **kwargs):
        raise NotImplementedError

    def chat_stream(self, messages, **kwargs):
        return iter([])


def _make_client(model) -> TestClient:
    reg = ModalityRegistry()
    reg.register("chat/completion", model)
    app = create_app(registry=reg, routers={"chat/completion": build_router(reg)})
    return TestClient(app)


# --- Discovery --------------------------------------------------------------

def test_model_optional_paths_and_discovery():
    assert MODEL_OPTIONAL_PATHS == ("/completion",)
    routes = {r["path"]: r for r in DISCOVERY["routes"]}
    assert routes["/v1/completions"]["mcp_tool"] == "muse_complete"
    assert routes["/v1/completions"]["compat"] == "openai:completions"
    assert routes["/completion"]["mcp_tool"] is None
    assert routes["/completion"]["compat"] == "llama_server:completion"


# --- POST /v1/completions ---------------------------------------------------

def test_v1_completions_forwards_fields_and_passes_the_result_through():
    model = _FakeCompletionModel()
    client = _make_client(model)
    fields = {
        "max_tokens": 16, "temperature": 0.1, "grammar": 'root ::= " world"',
        "cache_prompt": True, "stop": ["\n"], "seed": 42, "top_k": 40,
        "min_p": 0.05, "echo": True, "logprobs": 2, "frequency_penalty": 0.3,
    }
    r = client.post("/v1/completions", json={"model": "fake-llama", "prompt": "hello", **fields})
    assert r.status_code == 200
    assert model.calls == [("hello", False, fields)]
    body = r.json()
    # Only model is muse's; the backend's own build fingerprint is not passed
    # off as muse provenance.
    expected = {**_OPENAI_RESULT, "model": "fake-llama"}
    expected.pop("system_fingerprint")
    assert body == expected


def test_v1_completions_streaming_passes_chunks_through():
    client = _make_client(_FakeCompletionModel())
    with client.stream("POST", "/v1/completions", json={"prompt": "hi", "stream": True}) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        body = r.read().decode()
    payloads = [d for e, d in iter_sse_events(body.splitlines()) if e is None]
    assert payloads[-1] == "[DONE]"
    parsed = [json.loads(p) for p in payloads[:-1]]
    assert [p["choices"][0]["text"] for p in parsed] == [" wor", "ld"]
    assert all(p["model"] == "fake-llama" for p in parsed)


def test_v1_completions_prompt_list_handling():
    model = _FakeCompletionModel()
    client = _make_client(model)
    ok = client.post("/v1/completions", json={"prompt": ["single"]})
    assert ok.status_code == 200
    # Forwarded unchanged.
    assert model.calls[-1][0] == ["single"]

    empty = client.post("/v1/completions", json={"prompt": []})
    assert empty.status_code == 400
    assert empty.json()["error"]["code"] == "invalid_prompt"

    batch = client.post("/v1/completions", json={"prompt": ["a", "b"]})
    assert batch.status_code == 400
    assert batch.json()["error"]["code"] == "invalid_prompt"


def test_v1_completions_unsupported_backend_returns_400():
    client = _make_client(_ChatOnlyModel())
    r = client.post("/v1/completions", json={"model": "vlm-only", "prompt": "hi"})
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "completions_not_supported"

    r_stream = client.post(
        "/v1/completions",
        json={"model": "vlm-only", "prompt": "hi", "stream": True},
    )
    assert r_stream.status_code == 400
    assert r_stream.json()["error"]["code"] == "completions_not_supported"


def test_v1_completions_unknown_model_returns_404():
    client = _make_client(_FakeCompletionModel())
    r = client.post("/v1/completions", json={"model": "missing", "prompt": "hi"})
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "model_not_found"


@pytest.mark.parametrize("payload", [
    {"prompt": "hi", "max_tokens": 0},
    {"prompt": "hi", "n_predict": 0},
    {"prompt": "hi", "n_predict": 1_000_000},
    {"prompt": "hi", "max_completion_tokens": 1_000_000},
    {"prompt": "hi", "temperature": 2.5},
    {"prompt": "hi", "logprobs": 21},
])
def test_v1_completions_validation_422(payload):
    client = _make_client(_FakeCompletionModel())
    r = client.post("/v1/completions", json=payload)
    assert r.status_code == 422


@pytest.mark.parametrize("payload, code", [
    ({"prompt": "hi", "extra_body": {"grammar": "root ::= 'a'"}}, "unsupported_parameter"),
    ({"prompt": "hi", "max_tokens": 8, "n_predict": 8}, "conflicting_parameters"),
])
def test_v1_completions_rejections_400(payload, code):
    client = _make_client(_FakeCompletionModel())
    r = client.post("/v1/completions", json=payload)
    assert r.status_code == 400
    assert r.json()["error"]["code"] == code


def test_v1_completions_relays_backend_refusal():
    class _Refusing(_FakeCompletionModel):
        def complete(self, prompt, *, native=False, **fields):
            raise BackendRequestError(400, "Only no echo is supported")

    r = _make_client(_Refusing()).post("/v1/completions", json={"prompt": "hi", "echo": True})
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "backend_rejected"
    assert "Only no echo is supported" in r.json()["error"]["message"]


def test_v1_completions_lock_and_stream_error():
    class _LockAndErrorModel:
        model_id = "lock-cmpl"

        def __init__(self) -> None:
            self._inference_lock = threading.Lock()
            self.lock_was_held = False

        def chat(self, messages, **kwargs):
            raise NotImplementedError

        def chat_stream(self, messages, **kwargs):
            return iter([])

        def complete(self, prompt, *, native=False, **kwargs):
            self.lock_was_held = self._inference_lock.locked()
            return {"choices": [{"text": "ok"}]}

        def complete_stream(self, prompt, *, native=False, **kwargs):
            assert self._inference_lock.locked()
            yield {"choices": [{"text": "part"}]}
            raise RuntimeError("boom")

    model = _LockAndErrorModel()
    client = _make_client(model)
    r = client.post("/v1/completions", json={"model": "lock-cmpl", "prompt": "hi"})
    assert r.status_code == 200
    assert model.lock_was_held is True

    with client.stream(
        "POST",
        "/v1/completions",
        json={"model": "lock-cmpl", "prompt": "hi", "stream": True},
    ) as resp:
        assert resp.status_code == 200
        body = resp.read().decode()

    events = list(iter_sse_events(body.splitlines()))
    assert events[-1] == (None, "[DONE]")
    error_events = [e for e in events if e[0] == "error"]
    assert len(error_events) == 1
    assert json.loads(error_events[0][1])["error"]["code"] == "internal_error"

    deadline = time.time() + 2.0
    while model._inference_lock.locked() and time.time() < deadline:
        time.sleep(0.01)
    assert not model._inference_lock.locked()


# --- POST /completion (native llama-server alias) ---------------------------

def test_llama_completion_non_streaming_passes_native_shape_through():
    model = _FakeCompletionModel()
    client = _make_client(model)
    fields = {"n_predict": 32, "grammar": 'root ::= "hello back"',
              "cache_prompt": True, "n_probs": 2, "samplers": ["top_k", "temperature"]}
    r = client.post("/completion", json={"prompt": "raw prompt", **fields})
    assert r.status_code == 200
    assert model.calls == [("raw prompt", True, fields)]
    assert r.json() == {**_NATIVE_RESULT, "model": "fake-llama"}
    assert "system_fingerprint" not in r.json()


def test_llama_completion_streaming_shape():
    client = _make_client(_FakeCompletionModel())
    with client.stream("POST", "/completion", json={"prompt": "raw prompt", "stream": True}) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        body = r.read().decode()

    payloads = [d for e, d in iter_sse_events(body.splitlines()) if e is None]
    assert "[DONE]" not in payloads
    parsed = [json.loads(p) for p in payloads]
    assert parsed == [
        {"content": "hello", "stop": False, "model": "fake-llama"},
        {"content": " back", "stop": True, "stopped_eos": True,
         "tokens_predicted": 2, "timings": {"predicted_n": 2}, "model": "fake-llama"},
    ]
