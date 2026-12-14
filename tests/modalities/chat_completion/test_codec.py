"""Tests for the chat/completion codec: the two fields muse owns."""
import json

import pytest

from muse.modalities.chat_completion.codec import DONE_SENTINEL, sse_data, stamp


def test_stamp_sets_catalog_id_and_fingerprint_and_keeps_the_rest():
    upstream = {
        "id": "chatcmpl-1", "model": "/models/x.gguf",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
        "timings": {"predicted_ms": 5},
        "system_fingerprint": "b12728-abc",
    }
    out = stamp(upstream, model_id="qwen", system_fingerprint="fp_muse")
    assert out == {**upstream, "model": "qwen", "system_fingerprint": "fp_muse"}
    assert upstream["model"] == "/models/x.gguf"  # input untouched


def test_stamp_removes_backend_fingerprint_when_muse_has_none():
    out = stamp({"model": "x", "system_fingerprint": "b12728"}, model_id="m")
    assert out == {"model": "m"}


def test_stamp_never_invents_usage():
    assert "usage" not in stamp({"choices": []}, model_id="m")


def test_stamp_without_fingerprint_leaves_it_alone():
    out = stamp({"content": "x"}, model_id="m", fingerprint=False)
    assert out == {"content": "x", "model": "m"}


def test_stamp_list_stamps_each_item():
    assert stamp([{"a": 1}, {"a": 2}], model_id="m", fingerprint=False) == [
        {"a": 1, "model": "m"}, {"a": 2, "model": "m"},
    ]


def test_stamp_rejects_non_dict():
    with pytest.raises(TypeError):
        stamp("text", model_id="m")


def test_sse_data_is_compact_json():
    assert json.loads(sse_data({"a": [1, 2]})) == {"a": [1, 2]}
    assert " " not in sse_data({"a": [1, 2]})


def test_done_sentinel():
    assert DONE_SENTINEL == "[DONE]"
