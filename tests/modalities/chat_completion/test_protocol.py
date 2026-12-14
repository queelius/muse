"""Tests for the chat/completion ChatModel protocol."""
from muse.modalities.chat_completion.protocol import BackendRequestError, ChatModel


def test_chat_model_protocol_is_structural():
    class Fake:
        model_id = "fake"

        def chat(self, messages, **fields):
            return {"object": "chat.completion"}

        def chat_stream(self, messages, **fields):
            yield {"object": "chat.completion.chunk"}

    assert isinstance(Fake(), ChatModel)


def test_object_without_methods_is_not_a_chat_model():
    class NotIt:
        model_id = "x"

    assert not isinstance(NotIt(), ChatModel)


def test_backend_request_error_keeps_status_and_message():
    e = BackendRequestError(400, "bad n")
    assert (e.status, e.message) == (400, "bad n")
