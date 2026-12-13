"""/v1/chat/completions router.

Two call shapes:
  - stream=False (default): non-streaming. Calls ChatModel.chat() once,
    returns OpenAI ChatCompletion JSON.
  - stream=True: SSE. Producer thread calls ChatModel.chat_stream() and
    pushes ChatChunk items into an asyncio.Queue; the response iterator
    reads from the queue and serializes to SSE `data:` lines plus a
    final `data: [DONE]` sentinel.

The producer thread is the shared `_common.streaming` helper (also used by
audio/speech), started on the first iteration of the response body, so we
do not buffer tokens on the server and an early disconnect cannot strand
the producer holding the model lock. Every token dispatches as produced.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel, Field, field_validator

from muse.core.errors import error_response
from muse.core.registry import ModalityRegistry
from muse.modalities._common.openapi import media_responses
from muse.modalities._common.streaming import threaded_sse_response
from muse.modalities._native_offload import run_native_offload
from muse.modalities.chat_completion.codec import (
    DONE_SENTINEL,
    chunk_to_sse_data,
    completion_chunk_to_llama_sse_data,
    completion_chunk_to_sse_data,
    completion_result_to_llama_dict,
    completion_result_to_openai_dict,
    result_to_openai_dict,
)
from muse.modalities.chat_completion.protocol import (
    CompletionChoice,
    CompletionChunk,
    CompletionResult,
)
from muse.modalities._common.images import (
    ImageInputError,
    close_decoded_images,
    decode_image_input,
    image_error_response,
    ImageDimensionsError,
    ImagePixelBudget,
)


logger = logging.getLogger(__name__)

MODALITY = "chat/completion"

_MAX_MESSAGES = 256
_MAX_TOOLS = 128
_MAX_IMAGES = 16
_MAX_OUTPUT_TOKENS = 32_768
_STREAM_QUEUE_DEPTH = 64
_STREAM_POLL_SECONDS = 0.1
_STANDARD_BACKEND_KEYS = frozenset({
    "temperature", "top_p", "max_tokens", "stop", "seed", "tools",
    "tool_choice", "response_format", "logprobs", "top_logprobs",
    "grammar", "cache_prompt",
})
_COMPLETION_STANDARD_BACKEND_KEYS = frozenset({
    "temperature", "top_p", "max_tokens", "n_predict", "stop", "seed",
    "cache_prompt", "grammar", "logprobs", "echo",
})


class ChatCompletionRequest(BaseModel):
    """OpenAI-shape request. Most fields are passthrough to the backend."""
    model: str | None = None
    messages: list[dict] = Field(..., min_length=1, max_length=_MAX_MESSAGES)
    stream: bool = False
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    max_tokens: int | None = Field(default=None, ge=1, le=_MAX_OUTPUT_TOKENS)
    stop: str | list[str] | None = None
    seed: int | None = None
    tools: list[dict] | None = Field(default=None, max_length=_MAX_TOOLS)
    tool_choice: str | dict | None = None
    response_format: dict | None = None
    logprobs: bool | None = None
    top_logprobs: int | None = Field(default=None, ge=0, le=20)
    grammar: str | None = None
    cache_prompt: bool | None = None
    extra_body: dict | None = None

    @field_validator("messages")
    @classmethod
    def _non_empty_messages(cls, v: list[dict]) -> list[dict]:
        if not v:
            raise ValueError("messages must be non-empty")
        return v

    @field_validator("extra_body")
    @classmethod
    def _no_standard_key_override(cls, value: dict | None) -> dict | None:
        if not value:
            return value
        overlap = sorted(_STANDARD_BACKEND_KEYS.intersection(value))
        if overlap:
            raise ValueError(
                "extra_body cannot override validated top-level fields: "
                + ", ".join(overlap)
            )
        # Common aliases can otherwise bypass max_tokens and hand a backend
        # an effectively unlimited generation request.
        token_aliases = sorted({"max_new_tokens", "max_length"}.intersection(value))
        if token_aliases:
            raise ValueError(
                "use the bounded top-level max_tokens field instead of: "
                + ", ".join(token_aliases)
            )
        return value

    def backend_kwargs(self) -> dict:
        """Dict of kwargs to forward to ChatModel.chat()/chat_stream().

        Omits `model` (routing metadata) and `stream` (handled by the
        route, not the backend). extra_body spreads in raw.
        """
        out: dict[str, Any] = {}
        for key in (
            "temperature", "top_p", "max_tokens", "stop", "seed",
            "tools", "tool_choice", "response_format", "logprobs",
            "top_logprobs", "grammar", "cache_prompt",
        ):
            val = getattr(self, key)
            if val is not None:
                out[key] = val
        if self.extra_body:
            out.update(self.extra_body)
        return out


class TextCompletionRequest(BaseModel):
    """OpenAI `/v1/completions` and native llama-server `/completion` request."""
    model: str | None = None
    prompt: str | list[str]
    max_tokens: int | None = Field(default=None, ge=1, le=_MAX_OUTPUT_TOKENS)
    n_predict: int | None = Field(default=None, ge=1, le=_MAX_OUTPUT_TOKENS)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    stop: str | list[str] | None = None
    seed: int | None = None
    stream: bool = False
    cache_prompt: bool | None = None
    grammar: str | None = None
    logprobs: int | None = Field(default=None, ge=0, le=20)
    echo: bool = False
    extra_body: dict | None = None

    @field_validator("extra_body")
    @classmethod
    def _no_standard_key_override(cls, value: dict | None) -> dict | None:
        if not value:
            return value
        overlap = sorted(_COMPLETION_STANDARD_BACKEND_KEYS.intersection(value))
        if overlap:
            raise ValueError(
                "extra_body cannot override validated top-level fields: "
                + ", ".join(overlap)
            )
        token_aliases = sorted({"max_new_tokens", "max_length"}.intersection(value))
        if token_aliases:
            raise ValueError(
                "use the bounded top-level max_tokens field instead of: "
                + ", ".join(token_aliases)
            )
        return value

    def effective_max_tokens(self) -> int | None:
        return self.max_tokens if self.max_tokens is not None else self.n_predict

    def effective_prompt(self) -> str:
        if isinstance(self.prompt, str):
            return self.prompt
        if len(self.prompt) == 0:
            raise ValueError("prompt list must be non-empty")
        if len(self.prompt) > 1:
            raise ValueError(
                "batch prompts (list with more than 1 element) are not "
                "supported; pass a single string prompt"
            )
        return self.prompt[0]

    def backend_kwargs(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        max_tokens = self.effective_max_tokens()
        if max_tokens is not None:
            out["max_tokens"] = max_tokens
        for key in (
            "temperature", "top_p", "stop", "seed",
            "cache_prompt", "grammar", "logprobs",
        ):
            val = getattr(self, key)
            if val is not None:
                out[key] = val
        if self.echo:
            out["echo"] = True
        if self.extra_body:
            out.update(self.extra_body)
        return out


def _normalize_completion_result(
    raw: Any, *, model_id: str,
) -> CompletionResult:
    """Normalize either a CompletionResult or a native dict into CompletionResult."""
    if isinstance(raw, CompletionResult):
        return raw
    if not isinstance(raw, dict):
        raise TypeError(
            f"completion backend returned unsupported type {type(raw).__name__}"
        )

    text = str(raw.get("content") if "content" in raw else raw.get("text", ""))
    finish_reason = raw.get("finish_reason")
    if finish_reason is None:
        if raw.get("stopped_limit") or raw.get("stop_type") == "limit":
            finish_reason = "length"
        elif (
            raw.get("stopped_eos")
            or raw.get("stopped_word")
            or raw.get("stop_type") in ("eos", "word")
            or raw.get("stop")
        ):
            finish_reason = "stop"
        else:
            finish_reason = "stop"

    prompt_tokens = int(
        raw.get("tokens_evaluated", raw.get("prompt_tokens", 0)) or 0
    )
    completion_tokens = int(
        raw.get("tokens_predicted", raw.get("completion_tokens", 0)) or 0
    )
    if isinstance(raw.get("usage"), dict):
        usage = raw["usage"]
    else:
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }

    metadata: dict[str, Any] = {
        "tokens_evaluated": prompt_tokens,
        "tokens_predicted": completion_tokens,
    }
    for key in (
        "timings", "stopped_eos", "stopped_limit",
        "stopped_word", "stopping_word", "stop_type",
    ):
        if key in raw:
            metadata[key] = raw[key]

    return CompletionResult(
        id=str(raw.get("id") or f"cmpl-{uuid.uuid4().hex[:24]}"),
        model_id=model_id,
        created=int(raw.get("created") or int(time.time())),
        choices=[CompletionChoice(
            index=0,
            text=text,
            finish_reason=finish_reason,
            logprobs=raw.get("logprobs"),
        )],
        usage=usage,
        metadata=metadata,
    )


def _normalize_completion_chunk(
    raw: Any, *, model_id: str, comp_id: str, created: int,
) -> CompletionChunk:
    """Normalize either a CompletionChunk or a native stream dict into CompletionChunk."""
    if isinstance(raw, CompletionChunk):
        return raw
    if not isinstance(raw, dict):
        raise TypeError(
            f"completion stream backend yielded unsupported type {type(raw).__name__}"
        )

    text = str(raw.get("content") if "content" in raw else raw.get("text", ""))
    finish_reason = raw.get("finish_reason")
    if finish_reason is None and raw.get("stop"):
        if raw.get("stopped_limit") or raw.get("stop_type") == "limit":
            finish_reason = "length"
        else:
            finish_reason = "stop"

    metadata = {
        key: raw[key]
        for key in (
            "tokens_predicted", "tokens_evaluated", "timings",
            "stopped_eos", "stopped_limit", "stopped_word",
            "stopping_word", "stop_type",
        )
        if key in raw
    }

    return CompletionChunk(
        id=str(raw.get("id") or comp_id),
        model_id=model_id,
        created=int(raw.get("created") or created),
        choice_index=int(raw.get("index", 0)),
        text=text,
        finish_reason=finish_reason,
        metadata=metadata,
    )


class _ImageDecodeError(Exception):
    """Raised by _decode_image_parts with a structured error code + message.

    The route handler catches this and translates to a 400 with the
    OpenAI-shape error envelope, or returns ``response`` as-is when set (a
    typed image-input error rendered through the shared image error table).
    """
    def __init__(self, code: str, message: str, response: Any = None) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.response = response


async def _decode_image_parts(
    messages: list[dict],
    supports_vision: bool,
    supports_multi_image: bool,
    model_id: str,
) -> list[dict]:
    """Walk messages; validate + decode any image_url parts; return rewritten list.

    Pre-dispatch step that runs before ChatModel.chat()/chat_stream() to:
      - Detect image_url parts in any message.content list
      - Reject capability mismatches (vision_not_supported, too_many_images)
      - Validate part shape (invalid_content_part, unsupported_content_type)
      - Decode each url via decode_image_input (data: or http(s)://)
      - Rewrite the part as {type: image, image: <PIL.Image>} so the
        backend consumes a uniform muse-internal shape

    Capability flags come from the registry manifest (not instance attrs)
    so resolver-pulled VLMs whose capabilities live in the synthesized
    manifest are correctly gated.

    Check order per spec:
      1. unsupported_content_type  (early reject, no further work)
      2. supports_vision            (early reject before any fetch)
      3. invalid_content_part       (url field present)
      4. decode                     (only after all gates pass)

    The too_many_images count check runs in a first pass over the whole
    conversation (total image_url parts across all messages, not per
    message) before the decode loop, so a single-image model is gated on
    the conversation total and we don't waste fetches on a request that is
    about to 400.

    Raises _ImageDecodeError with a structured error code + message.

    Returns the original `messages` list unchanged when no image_url parts
    are found, preserving byte-identical behaviour for text-only requests.
    """
    # First pass over the WHOLE conversation: gate too_many_images on the
    # total image_url count, not per-message. A model with
    # supports_multi_image=False handles exactly one image; N messages each
    # carrying a single image still overflows it, yet per-message counting
    # (image_count <= 1 in every message) would wrongly admit them. Counting
    # here, before the decode loop, also avoids wasted HTTP fetches.
    decoded_images: list[Any] = []

    def _abort(code: str, message: str, response: Any = None) -> None:
        close_decoded_images(decoded_images)
        raise _ImageDecodeError(code, message, response)

    total_image_count = sum(
        1
        for msg in messages
        if isinstance(msg.get("content"), list)
        for part in msg["content"]
        if isinstance(part, dict) and part.get("type") == "image_url"
    )
    if total_image_count > 1 and not supports_multi_image:
        _abort(
            "too_many_images",
            f"model {model_id!r} accepts only 1 image per conversation; "
            f"got {total_image_count}",
        )
    if total_image_count > _MAX_IMAGES:
        _abort(
            "too_many_images",
            f"a conversation may contain at most {_MAX_IMAGES} images; "
            f"got {total_image_count}",
        )

    budget = ImagePixelBudget() if total_image_count else None
    has_any_image = False
    new_messages: list[dict] = []
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            new_messages.append(msg)
            continue

        new_content: list[Any] = []
        for part in content:
            if not isinstance(part, dict):
                new_content.append(part)
                continue
            ptype = part.get("type")
            if ptype == "text":
                new_content.append(part)
            elif ptype == "image_url":
                has_any_image = True
                # 1. Unsupported content-type check is for non-image_url
                #    types (handled in the else branch below).
                # 2. supports_vision check before url validation or decode.
                if not supports_vision:
                    _abort(
                        "vision_not_supported",
                        f"model {model_id!r} does not support vision input; "
                        f"pick a model with supports_vision=true",
                    )
                # 3. url field present.
                image_url = part.get("image_url")
                if not isinstance(image_url, dict):
                    _abort(
                        "invalid_content_part",
                        "image_url part must contain an object with a url field",
                    )
                url = image_url.get("url")
                if not isinstance(url, str) or not url:
                    _abort(
                        "invalid_content_part",
                        "image_url part missing required string url field",
                    )
                # 4. decode.
                try:
                    img = await decode_image_input(url, budget=budget)
                except ImageInputError as ie:
                    if isinstance(ie, ImageDimensionsError) and ie.limit == "total_pixels":
                        _abort("image_budget_exceeded", str(ie))
                    # The shared table: 413 for byte/pixel caps, 400
                    # invalid_image for undecodable input.
                    _abort(ie.code, str(ie), image_error_response(ie))
                except ValueError as ve:
                    _abort(
                        "invalid_image",
                        f"could not decode image: {ve}",
                    )
                except BaseException:
                    close_decoded_images(decoded_images)
                    raise
                decoded_images.append(img)
                new_content.append({"type": "image", "image": img})
            elif ptype is None:
                new_content.append(part)
            else:
                # 1. unsupported content type: always reject first.
                _abort(
                    "unsupported_content_type",
                    f"content type {ptype!r} not supported; "
                    f"allowed: text, image_url",
                )
        new_messages.append({**msg, "content": new_content})
    return new_messages if has_any_image else messages


def _decoded_message_images(messages: list[dict]) -> list[Any]:
    """Collect request-owned images produced by `_decode_image_parts`."""
    return [
        part["image"]
        for message in messages
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if isinstance(part, dict)
        and part.get("type") == "image"
        and "image" in part
    ]


def build_router(registry: ModalityRegistry) -> APIRouter:
    router = APIRouter(tags=["chat/completion"])
    responses = media_responses(
        "JSON completion or server-sent events when stream is true.",
        text=("text/event-stream",),
    )

    @router.post("/v1/chat/completions", responses=responses)
    async def chat_completions(req: ChatCompletionRequest):
        model = registry.get_or_404(MODALITY, req.model)

        # The registry keys every model by its model_id, so the resolved
        # model's id is what answered (req.model may have been None).
        effective_id = model.model_id

        # Read capability flags from the registry manifest (NOT instance
        # attrs) so resolver-pulled VLMs whose capabilities live in the
        # synthesized manifest are correctly gated.
        caps = registry.capabilities(MODALITY, effective_id)
        supports_vision = caps.get("supports_vision", False)
        supports_multi_image = caps.get("supports_multi_image", False)

        # Pre-dispatch: decode image_url content parts and validate
        # capability flags BEFORE branching on stream/non-stream so that
        # errors always surface as 400 (never as mid-stream SSE errors).
        try:
            messages = await _decode_image_parts(
                req.messages,
                supports_vision=supports_vision,
                supports_multi_image=supports_multi_image,
                model_id=effective_id,
            )
        except _ImageDecodeError as e:
            if e.response is not None:
                return e.response
            return error_response(400, e.code, e.message)

        decoded_images = _decoded_message_images(messages)

        # One catalog read per request, off the event loop.
        from muse.core.provenance import lookup_revision, system_fingerprint
        fingerprint = system_fingerprint(
            await asyncio.to_thread(lookup_revision, effective_id)
        )

        kwargs = req.backend_kwargs()

        # If the request asks for tool calling, warn when the loaded
        # model isn't known to support it. Tool-call quality is a
        # property of the model + chat_format combination; muse doesn't
        # block the request, but a warning lets the user know structured
        # tool_calls may not appear and the model may emit raw text in
        # `content` instead.
        if req.tools is not None:
            # Read supports_tools from the manifest capabilities first (same
            # source as the vision flags above) so resolver-pulled GGUFs,
            # whose tool support lives in the synthesized manifest rather
            # than on the instance, are gated correctly; fall back to the
            # instance attribute for bundled scripts that set it directly.
            supports = caps.get("supports_tools", getattr(model, "supports_tools", None))
            if supports is False:
                logger.warning(
                    "model %s is not known to support tool calling; "
                    "structured tool_calls may not appear in the response",
                    getattr(model, "model_id", "?"),
                )
            elif supports is None:
                logger.warning(
                    "tool support for model %s is unknown; "
                    "structured tool_calls may not appear in the response. "
                    "If you know this model works, set "
                    "capabilities.chat_format in its manifest "
                    "(see docs/CHAT_COMPLETION.md)",
                    getattr(model, "model_id", "?"),
                )

        if not req.stream:
            def _call_chat():
                with model._inference_lock:
                    return model.chat(messages, **kwargs)
            abandoned = False
            try:
                result = await run_native_offload(
                    _call_chat,
                    cleanup_abandoned=(
                        lambda _result: close_decoded_images(decoded_images)
                    ),
                )
            except asyncio.CancelledError:
                abandoned = True
                raise
            finally:
                if not abandoned:
                    close_decoded_images(decoded_images)
            return result_to_openai_dict(result, system_fingerprint=fingerprint)

        def _error_event() -> dict:
            # A structured mid-stream failure without backend paths, driver
            # text, or secrets.
            payload = {"error": {
                "code": "internal_error",
                "message": "chat streaming backend failed; see server logs",
                "type": "server_error",
            }}
            return {"event": "error", "data": json.dumps(payload)}

        return threaded_sse_response(
            lock=model._inference_lock,
            open_stream=lambda: model.chat_stream(messages, **kwargs),
            encode=lambda chunk: {
                "data": chunk_to_sse_data(chunk, system_fingerprint=fingerprint),
            },
            done_events=({"data": DONE_SENTINEL},),
            error_event=_error_event,
            label="chat",
            queue_depth=_STREAM_QUEUE_DEPTH,
            poll_seconds=_STREAM_POLL_SECONDS,
            on_finish=lambda: close_decoded_images(decoded_images),
        )

    async def _handle_completion(
        req: TextCompletionRequest, *, llama_native: bool,
    ):
        model = registry.get_or_404(MODALITY, req.model)
        effective_id = model.model_id

        try:
            prompt = req.effective_prompt()
        except ValueError as e:
            return error_response(400, "invalid_prompt", str(e))

        kwargs = req.backend_kwargs()

        if not req.stream:
            complete_fn = getattr(model, "complete", None)
            if not callable(complete_fn):
                return error_response(
                    400,
                    "completions_not_supported",
                    f"model {effective_id!r} does not support text completions",
                )

            fingerprint = None
            if not llama_native:
                from muse.core.provenance import lookup_revision, system_fingerprint
                fingerprint = system_fingerprint(
                    await asyncio.to_thread(lookup_revision, effective_id)
                )

            def _call_complete():
                with model._inference_lock:
                    return complete_fn(prompt, **kwargs)

            raw = await run_native_offload(_call_complete)
            result = _normalize_completion_result(raw, model_id=effective_id)
            if llama_native:
                return completion_result_to_llama_dict(result)
            return completion_result_to_openai_dict(
                result, system_fingerprint=fingerprint,
            )

        complete_stream_fn = getattr(model, "complete_stream", None)
        if not callable(complete_stream_fn):
            return error_response(
                400,
                "completions_not_supported",
                f"model {effective_id!r} does not support streaming text completions",
            )

        fingerprint = None
        if not llama_native:
            from muse.core.provenance import lookup_revision, system_fingerprint
            fingerprint = system_fingerprint(
                await asyncio.to_thread(lookup_revision, effective_id)
            )

        comp_id = f"cmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        def _error_event() -> dict:
            payload = {"error": {
                "code": "internal_error",
                "message": "completion streaming backend failed; see server logs",
                "type": "server_error",
            }}
            return {"event": "error", "data": json.dumps(payload)}

        def _encode_chunk(raw_chunk: Any) -> dict:
            chunk = _normalize_completion_chunk(
                raw_chunk,
                model_id=effective_id,
                comp_id=comp_id,
                created=created,
            )
            if llama_native:
                return {"data": completion_chunk_to_llama_sse_data(chunk)}
            return {
                "data": completion_chunk_to_sse_data(
                    chunk, system_fingerprint=fingerprint,
                ),
            }

        done_events = () if llama_native else ({"data": DONE_SENTINEL},)
        return threaded_sse_response(
            lock=model._inference_lock,
            open_stream=lambda: complete_stream_fn(prompt, **kwargs),
            encode=_encode_chunk,
            done_events=done_events,
            error_event=_error_event,
            label="completion",
            queue_depth=_STREAM_QUEUE_DEPTH,
            poll_seconds=_STREAM_POLL_SECONDS,
        )

    @router.post("/v1/completions", responses=responses)
    async def text_completions(req: TextCompletionRequest):
        return await _handle_completion(req, llama_native=False)

    @router.post("/completion", responses=responses)
    async def llama_completion(req: TextCompletionRequest):
        return await _handle_completion(req, llama_native=True)

    return router
