"""/v1/chat/completions, /v1/completions and /completion routers.

Request fields follow one rule: every field is forwarded to the backend
unchanged, or the request is rejected with 400 naming the field. Muse owns
`model` (routing; responses always carry the catalog id), `stream`, the
request-size limits below (422 when exceeded) and image inputs (decoded
here and refused for a model without vision). Unknown fields are
forwarded: llama-server validates the fields it implements. A backend
that cannot honour every field lists the ones it can in `request_fields`.

Streaming runs the backend iterator on the shared `_common.streaming`
producer thread, started on the first iteration of the response body, so
tokens dispatch as produced and an early disconnect cannot strand the
producer holding the model lock.
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field

from muse.core.errors import error_response
from muse.core.registry import ModalityRegistry
from muse.modalities._common.openapi import media_responses
from muse.modalities._common.streaming import threaded_sse_response
from muse.modalities._native_offload import run_native_offload
from muse.modalities.chat_completion.codec import DONE_SENTINEL, sse_data, stamp
from muse.modalities.chat_completion.protocol import BackendRequestError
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
# Every name llama-server reads as the output-token limit. Each is bounded
# like max_tokens, and a request may send only one.
_TOKEN_LIMIT_FIELDS = ("max_tokens", "max_completion_tokens", "n_predict")
# llama-server fields that steer the shared server process (a slot, loaded
# adapters) or multiply the work of one request. Muse owns these, so a
# request that sends one is refused.
_SERVER_CONTROL_FIELDS = ("id_slot", "lora", "n_cmpl", "n")


class _ForwardedRequest(BaseModel):
    """Fields muse validates; every other field is kept and forwarded."""
    model_config = ConfigDict(extra="allow")

    model: str | None = None
    stream: bool = False
    max_tokens: int | None = Field(default=None, ge=1, le=_MAX_OUTPUT_TOKENS)
    max_completion_tokens: int | None = Field(default=None, ge=1, le=_MAX_OUTPUT_TOKENS)
    n_predict: int | None = Field(default=None, ge=1, le=_MAX_OUTPUT_TOKENS)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    n_probs: int | None = Field(default=None, ge=0, le=20)

    def forwarded_fields(self, *, exclude: set[str]) -> dict[str, Any]:
        """The fields the backend receives. A null field counts as absent."""
        return self.model_dump(
            exclude_none=True, exclude={"model", "stream", *exclude},
        )


class ChatCompletionRequest(_ForwardedRequest):
    """OpenAI chat request plus any llama-server field.

    The declared fields document the common ones (OpenAPI, MCP tools);
    undeclared fields are forwarded the same way.
    """
    messages: list[dict] = Field(..., min_length=1, max_length=_MAX_MESSAGES)
    tools: list[dict] | None = Field(default=None, max_length=_MAX_TOOLS)
    tool_choice: str | dict | None = None
    response_format: dict | None = None
    stop: str | list[str] | None = None
    seed: int | None = None
    logprobs: bool | None = None
    top_logprobs: int | None = Field(default=None, ge=0, le=20)
    grammar: str | None = None
    cache_prompt: bool | None = None


class TextCompletionRequest(_ForwardedRequest):
    """OpenAI `/v1/completions` or native llama-server `/completion` request."""
    prompt: str | list[str]
    stop: str | list[str] | None = None
    seed: int | None = None
    logprobs: int | None = Field(default=None, ge=0, le=20)
    grammar: str | None = None
    cache_prompt: bool | None = None
    echo: bool | None = None


def _field_error(model: Any, model_id: str, fields: dict[str, Any]) -> Any:
    """A 400 response for fields muse will not forward, else None."""
    if "extra_body" in fields:
        return error_response(
            400, "unsupported_parameter",
            "extra_body is not a request field; send backend fields at the "
            "top level of the body (the OpenAI SDK's extra_body does this)",
        )
    control = [name for name in _SERVER_CONTROL_FIELDS
               if name in fields and not (name in ("n", "n_cmpl") and fields[name] == 1)]
    if control:
        return error_response(
            400, "unsupported_parameter",
            f"{', '.join(control)}: muse does not forward fields that select a "
            "server slot, change loaded adapters or ask for several completions "
            "in one request; send one request per completion",
        )
    limits = [name for name in _TOKEN_LIMIT_FIELDS if name in fields]
    if len(limits) > 1:
        return error_response(
            400, "conflicting_parameters",
            f"send one output-token limit, not {', '.join(limits)}",
        )
    accepted = getattr(model, "request_fields", None)
    if accepted is not None:
        unsupported = sorted(set(fields) - set(accepted))
        if unsupported:
            return error_response(
                400, "unsupported_parameter",
                f"model {model_id!r} does not support: {', '.join(unsupported)} "
                f"(supported: {', '.join(sorted(accepted))})",
            )
    return None


def _rejected(e: BackendRequestError) -> Any:
    return error_response(e.status, "backend_rejected", f"llama-server: {e.message}")


def _stream_error_event(label: str):
    def _event(exc: BaseException | None = None) -> dict:
        if isinstance(exc, BackendRequestError):
            payload = {"error": {
                "code": "backend_rejected",
                "message": f"llama-server: {exc.message}",
                "type": "invalid_request_error",
            }}
        else:
            # No backend paths, driver text or secrets in a server failure.
            payload = {"error": {
                "code": "internal_error",
                "message": f"{label} streaming backend failed; see server logs",
                "type": "server_error",
            }}
        return {"event": "error", "data": json.dumps(payload)}
    return _event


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

    async def _fingerprint(model_id: str) -> str | None:
        # One catalog read per request, off the event loop.
        from muse.core.provenance import lookup_revision, system_fingerprint
        return system_fingerprint(await asyncio.to_thread(lookup_revision, model_id))

    @router.post("/v1/chat/completions", responses=responses)
    async def chat_completions(req: ChatCompletionRequest):
        model = registry.get_or_404(MODALITY, req.model)
        # The registry keys every model by its model_id, so the resolved
        # model's id is what answered (req.model may have been None).
        effective_id = model.model_id
        fields = req.forwarded_fields(exclude={"messages"})
        rejected = _field_error(model, effective_id, fields)
        if rejected is not None:
            return rejected

        # Capability flags come from the registry manifest (not instance
        # attrs) so resolver-pulled models are gated by what they declare.
        caps = registry.capabilities(MODALITY, effective_id)

        # Decode image_url parts and check capabilities BEFORE branching on
        # stream, so these errors are always a 400, never a mid-stream event.
        try:
            messages = await _decode_image_parts(
                req.messages,
                supports_vision=caps.get("supports_vision", False),
                supports_multi_image=caps.get("supports_multi_image", False),
                model_id=effective_id,
            )
        except _ImageDecodeError as e:
            if e.response is not None:
                return e.response
            return error_response(400, e.code, e.message)

        decoded_images = _decoded_message_images(messages)
        fingerprint = await _fingerprint(effective_id)

        def _stamped(obj: Any) -> Any:
            return stamp(obj, model_id=effective_id, system_fingerprint=fingerprint)

        if not req.stream:
            def _call_chat():
                with model._inference_lock:
                    return model.chat(messages, **fields)
            abandoned = False
            try:
                result = await run_native_offload(
                    _call_chat,
                    cleanup_abandoned=(
                        lambda _result: close_decoded_images(decoded_images)
                    ),
                )
            except BackendRequestError as e:
                return _rejected(e)
            except asyncio.CancelledError:
                abandoned = True
                raise
            finally:
                if not abandoned:
                    close_decoded_images(decoded_images)
            return _stamped(result)

        return threaded_sse_response(
            lock=model._inference_lock,
            open_stream=lambda: model.chat_stream(messages, **fields),
            encode=lambda chunk: {"data": sse_data(_stamped(chunk))},
            done_events=({"data": DONE_SENTINEL},),
            error_event=_stream_error_event("chat"),
            label="chat",
            queue_depth=_STREAM_QUEUE_DEPTH,
            poll_seconds=_STREAM_POLL_SECONDS,
            on_finish=lambda: close_decoded_images(decoded_images),
        )

    async def _handle_completion(req: TextCompletionRequest, *, native: bool):
        model = registry.get_or_404(MODALITY, req.model)
        effective_id = model.model_id

        if isinstance(req.prompt, list) and len(req.prompt) != 1:
            return error_response(
                400, "invalid_prompt",
                "prompt must be a string or a list with exactly one string",
            )
        fields = req.forwarded_fields(exclude={"prompt"})
        rejected = _field_error(model, effective_id, fields)
        if rejected is not None:
            return rejected

        method = "complete_stream" if req.stream else "complete"
        backend = getattr(model, method, None)
        if not callable(backend):
            return error_response(
                400,
                "completions_not_supported",
                f"model {effective_id!r} does not support text completions",
            )

        # The native shape has no system_fingerprint.
        fingerprint = None if native else await _fingerprint(effective_id)

        def _stamped(obj: Any) -> Any:
            return stamp(
                obj, model_id=effective_id, system_fingerprint=fingerprint,
                fingerprint=not native,
            )

        if not req.stream:
            def _call_complete():
                with model._inference_lock:
                    return backend(req.prompt, native=native, **fields)
            try:
                result = await run_native_offload(_call_complete)
            except BackendRequestError as e:
                return _rejected(e)
            return _stamped(result)

        return threaded_sse_response(
            lock=model._inference_lock,
            open_stream=lambda: backend(req.prompt, native=native, **fields),
            encode=lambda chunk: {"data": sse_data(_stamped(chunk))},
            # llama-server's native stream ends without a [DONE] line.
            done_events=() if native else ({"data": DONE_SENTINEL},),
            error_event=_stream_error_event("completion"),
            label="completion",
            queue_depth=_STREAM_QUEUE_DEPTH,
            poll_seconds=_STREAM_POLL_SECONDS,
        )

    @router.post("/v1/completions", responses=responses)
    async def text_completions(req: TextCompletionRequest):
        return await _handle_completion(req, native=False)

    @router.post("/completion", responses=responses)
    async def llama_completion(req: TextCompletionRequest):
        return await _handle_completion(req, native=True)

    return router
