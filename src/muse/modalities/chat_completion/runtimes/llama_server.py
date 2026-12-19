"""LlamaServerModel: GGUF chat and text completion through a supervised ``llama-server``.

The runtime is a thin proxy. It forwards each request body to the matching
``llama-server`` endpoint unchanged (muse sets only ``messages`` /
``prompt`` and ``stream``) and returns the response objects as
``llama-server`` produced them. ``llama-server`` validates the fields; a
4xx answer becomes :class:`BackendRequestError`, which the route relays.
"""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any, Iterator

import httpx

from muse.core.llama_server import (
    LlamaServerProcess,
    ensure_llama_server_binary,
    probe_llama_server,
)
from muse.core.placement import native_placement
from muse.core.runtime_helpers import GGUF_DEFAULT_CONTEXT_LENGTH
from muse.modalities._common.gguf import gguf_path as _gguf_path, is_cpu_only
from muse.modalities.chat_completion.protocol import BackendRequestError

logger = logging.getLogger(__name__)

# Capability keys an older manifest may still carry. Each changed or lost
# its meaning, so loading such a manifest is an error rather than a silent
# change of behaviour.
REMOVED_CAPABILITIES = {
    "parallel": (
        "renamed to parallel_slots; each slot now gets the full context_length"
    ),
    "chat_format": "removed; llama-server uses the chat template embedded in the GGUF",
    "chat_template": "removed; llama-server uses the chat template embedded in the GGUF",
    "no_jinja": (
        "removed; send chat_template_kwargs (for example "
        '{"enable_thinking": false}) with the request instead'
    ),
    "cont_batching": "removed; llama-server always batches continuously",
    "cache_prompt": (
        "removed; llama-server caches prompts by default; send cache_prompt "
        "with the request to change it"
    ),
}


def _check_removed_capabilities(model_id: str, kwargs: dict[str, Any]) -> None:
    found = sorted(key for key in kwargs if key in REMOVED_CAPABILITIES)
    if not found:
        return
    details = "; ".join(f"{key}: {REMOVED_CAPABILITIES[key]}" for key in found)
    raise ValueError(
        f"model {model_id!r} has unsupported llama-server capabilities ({details}). "
        f"Edit the manifest, or run `muse models remove {model_id}` and "
        "`muse pull <uri>` again."
    )


class LlamaServerModel:
    """GGUF chat + text-completion backend backed by a supervised ``llama-server``."""

    model_id: str
    # llama-server validates request fields itself; the route forwards all.
    request_fields = None

    def __init__(
        self,
        *,
        model_id: str,
        hf_repo: str = "",
        local_dir: str | None = None,
        gguf_file: str,
        context_length: int = GGUF_DEFAULT_CONTEXT_LENGTH,
        parallel_slots: int = 1,
        n_gpu_layers: int = -1,
        device: str = "auto",
        n_threads: int | None = None,
        n_threads_batch: int | None = None,
        n_batch: int | None = None,
        flash_attn: str | None = None,
        use_mlock: bool = False,
        type_k: str | None = None,
        type_v: str | None = None,
        binary_path: str | None = None,
        **kwargs: Any,
    ) -> None:
        _check_removed_capabilities(model_id, kwargs)
        self.model_id = model_id
        self.hf_repo = hf_repo
        model_path = _gguf_path(local_dir, gguf_file)
        binary = ensure_llama_server_binary(
            binary_path=Path(binary_path) if binary_path else None,
        )

        if is_cpu_only(device, n_gpu_layers):
            placement = native_placement(device, n_gpu_layers, gpu_offload=False)
        else:
            gpu_offload, gpu_backend = probe_llama_server(binary)
            placement = native_placement(
                device, n_gpu_layers, gpu_offload=gpu_offload, gpu_backend=gpu_backend,
            )
        self.device = placement.device

        self._server = LlamaServerProcess(
            binary=binary,
            model_path=model_path,
            context_length=context_length,
            parallel_slots=parallel_slots,
            n_gpu_layers=placement.n_gpu_layers,
            n_threads=n_threads,
            n_threads_batch=n_threads_batch,
            n_batch=n_batch,
            flash_attn=flash_attn,
            use_mlock=use_mlock,
            type_k=type_k,
            type_v=type_v,
        )
        # One request per slot reaches llama-server; further requests wait
        # here. ModalityRegistry.register keeps an existing _inference_lock.
        self._inference_lock = threading.Semaphore(self._server.parallel_slots)
        logger.info(
            "starting llama-server for %s (%s, ctx=%d per slot, slots=%d, ngl=%d, device=%s)",
            model_id, model_path, self._server.context_length,
            self._server.parallel_slots, placement.n_gpu_layers, self.device,
        )
        self._server.start()
        self._client = httpx.Client(
            base_url=self._server.base_url, trust_env=False,
            timeout=httpx.Timeout(connect=10.0, read=None, write=30.0, pool=30.0),
        )

    def chat(self, messages: list[dict], **fields: Any) -> dict:
        return self._post("/v1/chat/completions", {**fields, "messages": messages})

    def chat_stream(self, messages: list[dict], **fields: Any) -> Iterator[dict]:
        return self._stream("/v1/chat/completions", {**fields, "messages": messages})

    def complete(self, prompt: Any, *, native: bool = False, **fields: Any) -> Any:
        return self._post(_completion_path(native), {**fields, "prompt": prompt})

    def complete_stream(
        self, prompt: Any, *, native: bool = False, **fields: Any,
    ) -> Iterator[dict]:
        return self._stream(_completion_path(native), {**fields, "prompt": prompt})

    def _post(self, path: str, body: dict[str, Any]) -> Any:
        resp = self._client.post(path, json={**body, "stream": False})
        _raise_for_status(resp)
        return resp.json()

    def _stream(self, path: str, body: dict[str, Any]) -> Iterator[dict]:
        with self._client.stream("POST", path, json={**body, "stream": True}) as resp:
            if resp.status_code >= 400:
                resp.read()
            _raise_for_status(resp)
            yield from _iter_sse_json(resp)

    @property
    def usable(self) -> bool:
        """False once the child ``llama-server`` has exited; worker ``/health``
        then reports 503 so the supervisor replaces the worker."""
        return self._server.is_alive()

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:  # noqa: BLE001
            logger.debug("error closing httpx client for %s", self.model_id, exc_info=True)
        self._server.stop()


def _completion_path(native: bool) -> str:
    return "/completion" if native else "/v1/completions"


def _raise_for_status(resp: httpx.Response) -> None:
    """Relay a 4xx refusal; any other failure is a server error."""
    if 400 <= resp.status_code < 500:
        message = resp.text
        try:
            error = resp.json().get("error")
            if isinstance(error, dict) and error.get("message"):
                message = str(error["message"])
        except (ValueError, AttributeError):
            pass
        raise BackendRequestError(resp.status_code, message)
    resp.raise_for_status()


def _iter_sse_json(resp: httpx.Response) -> Iterator[dict[str, Any]]:
    """Yield parsed JSON payloads from an SSE stream, stopping at ``[DONE]``."""
    for raw_line in resp.iter_lines():
        line = raw_line.strip()
        if not line.startswith("data:"):
            continue
        body = line[5:].strip()
        if body == "[DONE]":
            break
        if body:
            yield json.loads(body)
