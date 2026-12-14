"""Chat completion protocol.

Backends speak the OpenAI wire shape directly: `chat` returns a
`chat.completion` object as a plain dict and `chat_stream` yields
`chat.completion.chunk` dicts. A backend with raw prompt completions also
has `complete` / `complete_stream`, returning the shape of the route the
client called (`native=True` is llama-server's `/completion`, otherwise
OpenAI's `text_completion`). The route sets `model` to the catalog id and
`system_fingerprint` to muse's provenance value; everything else in the
backend's response reaches the client unchanged.

Request fields: the route forwards every request field except `model`,
`messages` / `prompt` and `stream` as keyword arguments. A backend that
cannot honour every field declares the ones it can in `request_fields`;
the route rejects any other field with 400 before calling it. A backend
without `request_fields` receives every field.
"""
from __future__ import annotations

from typing import Any, Iterator, Protocol, runtime_checkable


class BackendRequestError(Exception):
    """The backend refused the request (llama-server answered 4xx).

    The route relays `status` and `message` to the client.
    """

    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"{status}: {message}")
        self.status = status
        self.message = message


@runtime_checkable
class ChatModel(Protocol):
    """Backend protocol. Implementations satisfy this structurally;
    no base class needed."""

    model_id: str

    def chat(self, messages: list[dict], **fields: Any) -> dict:
        ...

    def chat_stream(self, messages: list[dict], **fields: Any) -> Iterator[dict]:
        ...
