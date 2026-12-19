"""Tests for the LlamaServerModel runtime: options, pass-through and errors."""
from __future__ import annotations

import json
import threading
from pathlib import Path

import httpx
import pytest

from fastapi.testclient import TestClient

from muse.core.registry import ModalityRegistry
from muse.core.server import create_app
from muse.modalities.chat_completion.protocol import BackendRequestError
from muse.modalities.chat_completion.runtimes import llama_server as rt


def _make_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    transport: httpx.MockTransport,
    *,
    gpu_probe: tuple[bool, str | None] = (True, "cuda"),
    **kwargs,
):
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"GGUF")
    fake_bin = tmp_path / "llama-server"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_bin.chmod(0o755)

    captured_server_kwargs: dict = {}
    stopped: list[bool] = []

    class _FakeServer:
        def __init__(self, **skw):
            captured_server_kwargs.update(skw)
            self.parallel_slots = skw["parallel_slots"]
            self.context_length = skw["context_length"]
            self.base_url = "http://127.0.0.1:9999"
            self.alive = True

        def start(self):
            return None

        def is_alive(self) -> bool:
            return self.alive

        def stop(self, timeout=5.0):
            self.alive = False
            stopped.append(True)

    monkeypatch.setattr(rt, "ensure_llama_server_binary", lambda **_: fake_bin)
    monkeypatch.setattr(rt, "probe_llama_server", lambda _bin: gpu_probe)
    monkeypatch.setattr(rt, "LlamaServerProcess", _FakeServer)

    real_client = httpx.Client
    monkeypatch.setattr(
        rt.httpx,
        "Client",
        lambda **ckw: real_client(base_url=ckw["base_url"], transport=transport),
    )

    model = rt.LlamaServerModel(
        model_id=kwargs.pop("model_id", "npc-qwen"),
        local_dir=str(tmp_path),
        gguf_file="model.gguf",
        **kwargs,
    )
    return model, captured_server_kwargs, stopped


def test_constructor_sets_slots_semaphore_and_server_options(tmp_path, monkeypatch):
    transport = httpx.MockTransport(lambda req: httpx.Response(200, json={}))
    model, skw, stopped = _make_runtime(
        tmp_path,
        monkeypatch,
        transport,
        parallel_slots=3,
        n_gpu_layers=-1,
        device="auto",
        context_length=4096,
        flash_attn="auto",
    )
    assert isinstance(model._inference_lock, threading.Semaphore)
    assert model._inference_lock._value == 3
    assert model.device == "cuda"
    assert skw["parallel_slots"] == 3
    assert skw["context_length"] == 4096
    assert skw["flash_attn"] == "auto"
    assert skw["n_gpu_layers"] == -1
    assert not {"chat_format", "no_jinja", "cont_batching", "parallel"} & set(skw)

    # ModalityRegistry preserves our Semaphore rather than replacing it with a Lock
    reg = ModalityRegistry()
    reg.register("chat/completion", model)
    assert isinstance(model._inference_lock, threading.Semaphore)

    model.close()
    assert stopped == [True]


def test_default_is_one_slot(tmp_path, monkeypatch):
    transport = httpx.MockTransport(lambda req: httpx.Response(200, json={}))
    model, skw, _ = _make_runtime(tmp_path, monkeypatch, transport)
    assert skw["parallel_slots"] == 1
    assert model._inference_lock._value == 1


@pytest.mark.parametrize("key", sorted(rt.REMOVED_CAPABILITIES))
def test_removed_capabilities_fail_with_the_fix(tmp_path, monkeypatch, key):
    transport = httpx.MockTransport(lambda req: httpx.Response(200, json={}))
    with pytest.raises(ValueError) as exc:
        _make_runtime(tmp_path, monkeypatch, transport, **{key: True})
    message = str(exc.value)
    assert key in message
    assert "muse models remove npc-qwen" in message


def test_chat_forwards_every_field_and_returns_response_unchanged(tmp_path, monkeypatch):
    seen_payloads: list[dict] = []
    upstream = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "/tmp/internal/model.gguf",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": '{"ok": true}'},
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16},
        "timings": {"predicted_per_second": 99.0},
    }

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json=upstream)

    model, _, _ = _make_runtime(tmp_path, monkeypatch, httpx.MockTransport(_handler))
    fields = {
        "grammar": 'root ::= "{" "\\"ok\\": true}"',
        "temperature": 0.2,
        "max_tokens": 32,
        "top_k": 40,
        "min_p": 0.05,
        "chat_template_kwargs": {"enable_thinking": False},
        "reasoning_format": "none",
        "frequency_penalty": 0.5,
        "presence_penalty": 0.1,
        "logit_bias": {"15": -100},
        "n": 1,
        "unknown_field": "forwarded",
    }
    res = model.chat([{"role": "user", "content": "hi"}], **fields)
    # The runtime returns llama-server's object as is; the route stamps model.
    assert res == upstream

    payload = seen_payloads[0]
    assert payload == {
        **fields, "messages": [{"role": "user", "content": "hi"}], "stream": False,
    }
    model.close()


def test_chat_stream_yields_upstream_chunks_including_usage(tmp_path, monkeypatch):
    sse_body = (
        'data: {"id":"c1","created":1,"model":"/bad/path.gguf","choices":[{"index":0,"delta":{"role":"assistant","content":"Hel"},"finish_reason":null}]}\n\n'
        'data: {"id":"c1","created":1,"model":"/bad/path.gguf","choices":[{"index":0,"delta":{"content":"lo"},"finish_reason":"stop"}]}\n\n'
        'data: {"id":"c1","created":1,"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}\n\n'
        "data: [DONE]\n\n"
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        assert payload["stream"] is True
        assert payload["stream_options"] == {"include_usage": True}
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_body.encode("utf-8"),
        )

    model, _, _ = _make_runtime(tmp_path, monkeypatch, httpx.MockTransport(_handler))
    chunks = list(model.chat_stream(
        [{"role": "user", "content": "hi"}], stream_options={"include_usage": True},
    ))
    assert len(chunks) == 3
    assert "".join(
        c["choices"][0]["delta"].get("content", "") for c in chunks[:2]
    ) == "Hello"
    assert chunks[-1]["usage"]["total_tokens"] == 5
    model.close()


def test_chat_relays_llama_server_refusal(tmp_path, monkeypatch):
    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": {
            "code": 400, "message": "Only one completion choice is allowed",
            "type": "invalid_request_error",
        }})

    model, _, _ = _make_runtime(tmp_path, monkeypatch, httpx.MockTransport(_handler))
    with pytest.raises(BackendRequestError) as exc:
        model.chat([{"role": "user", "content": "hi"}], n=2)
    assert exc.value.status == 400
    assert exc.value.message == "Only one completion choice is allowed"
    with pytest.raises(BackendRequestError):
        list(model.chat_stream([{"role": "user", "content": "hi"}], n=2))
    model.close()


def test_server_error_is_not_relayed_as_a_refusal(tmp_path, monkeypatch):
    transport = httpx.MockTransport(lambda req: httpx.Response(500, text="boom"))
    model, _, _ = _make_runtime(tmp_path, monkeypatch, transport)
    with pytest.raises(httpx.HTTPStatusError):
        model.chat([{"role": "user", "content": "hi"}])
    model.close()


@pytest.mark.parametrize("native, path", [(True, "/completion"), (False, "/v1/completions")])
def test_complete_posts_matching_endpoint_unchanged(tmp_path, monkeypatch, native, path):
    seen: list[tuple[str, dict]] = []
    upstream = {"content": " world", "stop": True, "tokens_predicted": 2,
                "timings": {"predicted_per_second": 120.5}}

    def _handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.path, json.loads(request.content.decode("utf-8"))))
        return httpx.Response(200, json=upstream)

    model, _, _ = _make_runtime(tmp_path, monkeypatch, httpx.MockTransport(_handler))
    res = model.complete(
        "hello", native=native, n_predict=2, stop=["\n"],
        grammar='root ::= " world"', cache_prompt=False, n_probs=3,
    )
    assert res == upstream
    assert seen == [(path, {
        "prompt": "hello", "stream": False, "n_predict": 2, "stop": ["\n"],
        "grammar": 'root ::= " world"', "cache_prompt": False, "n_probs": 3,
    })]
    model.close()


def test_complete_stream_yields_upstream_chunks(tmp_path, monkeypatch):
    sse_body = (
        'data: {"content":"foo","stop":false}\n\n'
        'data: {"content":"bar","stop":true,"stopped_eos":true,"tokens_predicted":2,"timings":{"predicted_ms":10}}\n\n'
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/completion"
        payload = json.loads(request.content.decode("utf-8"))
        assert payload["stream"] is True
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_body.encode("utf-8"),
        )

    model, _, _ = _make_runtime(tmp_path, monkeypatch, httpx.MockTransport(_handler))
    chunks = list(model.complete_stream("say foobar", native=True, n_predict=16))
    assert chunks == [
        {"content": "foo", "stop": False},
        {"content": "bar", "stop": True, "stopped_eos": True,
         "tokens_predicted": 2, "timings": {"predicted_ms": 10}},
    ]
    model.close()


def test_usable_tracks_server_liveness_and_worker_health(tmp_path, monkeypatch):
    transport = httpx.MockTransport(lambda req: httpx.Response(200, json={}))
    model, _, _ = _make_runtime(tmp_path, monkeypatch, transport)

    reg = ModalityRegistry()
    reg.register("chat/completion", model)
    client = TestClient(create_app(registry=reg, routers={}))

    assert model.usable is True
    healthy = client.get("/health")
    assert healthy.status_code == 200
    assert healthy.json()["status"] == "ok"

    # Simulate the child llama-server dying after startup.
    model._server.alive = False
    assert model.usable is False
    unhealthy = client.get("/health")
    assert unhealthy.status_code == 503
    body = unhealthy.json()
    assert body["status"] == "unusable"
    assert body["unusable_models"] == ["npc-qwen"]

    model.close()
    assert model.usable is False
