"""HFVisionLanguageModel: mocked-dep tests.

Module-level sentinels (torch, AutoModelForImageTextToText, AutoProcessor,
TextIteratorStreamer) get patched per-test; the autouse fixture restores
them on teardown.
"""
from unittest.mock import MagicMock
import pytest


@pytest.fixture(autouse=True)
def _reset_module_sentinels():
    import muse.modalities.chat_completion.runtimes.transformers_vlm as mod
    orig = (
        mod.torch, mod.AutoModelForImageTextToText,
        mod.AutoModelForVision2Seq, mod.AutoProcessor,
        mod.TextIteratorStreamer,
    )
    yield
    (
        mod.torch, mod.AutoModelForImageTextToText,
        mod.AutoModelForVision2Seq, mod.AutoProcessor,
        mod.TextIteratorStreamer,
    ) = orig


def test_raises_when_torch_not_installed(monkeypatch):
    import muse.modalities.chat_completion.runtimes.transformers_vlm as mod
    monkeypatch.setattr(mod, "_ensure_deps", lambda: None)
    mod.torch = None
    mod.AutoModelForImageTextToText = MagicMock()
    mod.AutoProcessor = MagicMock()
    with pytest.raises(RuntimeError, match="torch is not installed"):
        mod.HFVisionLanguageModel(
            model_id="m", hf_repo="x", device="cpu",
        )


def test_raises_when_transformers_too_old(monkeypatch):
    """When neither AutoModelForImageTextToText nor AutoModelForVision2Seq
    is importable, the error must mention transformers >= 4.46."""
    import muse.modalities.chat_completion.runtimes.transformers_vlm as mod
    monkeypatch.setattr(mod, "_ensure_deps", lambda: None)
    mod.torch = MagicMock()
    mod.AutoModelForImageTextToText = None
    mod.AutoModelForVision2Seq = None
    mod.AutoProcessor = None
    with pytest.raises(RuntimeError, match=r"transformers .* 4\.46"):
        mod.HFVisionLanguageModel(
            model_id="m", hf_repo="x", device="cpu",
        )


def test_prepare_inputs_extracts_text_and_images():
    """Walk a multimodal messages list; return (chat_template_text, images_list).

    Image parts arrive as {type: image, image: <PIL>} (route layer rewrites
    image_url to image). Text parts stay as strings.
    """
    import muse.modalities.chat_completion.runtimes.transformers_vlm as mod
    fake_processor = MagicMock()
    fake_processor.apply_chat_template = MagicMock(return_value="<rendered>")
    img1, img2 = MagicMock(name="pil1"), MagicMock(name="pil2")

    text, images = mod._prepare_inputs(
        [{
            "role": "user",
            "content": [
                {"type": "text", "text": "What's in these?"},
                {"type": "image", "image": img1},
                {"type": "image", "image": img2},
            ],
        }],
        fake_processor,
    )
    assert text == "<rendered>"
    assert images == [img1, img2]
    # The processor's apply_chat_template should have been called with
    # template-shape content (no PIL objects, just type tags).
    template_msgs = fake_processor.apply_chat_template.call_args.args[0]
    assert template_msgs[0]["content"] == [
        {"type": "text", "text": "What's in these?"},
        {"type": "image"},
        {"type": "image"},
    ]


def test_prepare_inputs_string_content_passthrough():
    """Legacy `content: "string"` shape preserved unchanged."""
    import muse.modalities.chat_completion.runtimes.transformers_vlm as mod
    fake_processor = MagicMock()
    fake_processor.apply_chat_template = MagicMock(return_value="<text-only>")

    text, images = mod._prepare_inputs(
        [{"role": "user", "content": "hello"}],
        fake_processor,
    )
    assert text == "<text-only>"
    assert images == []


def test_prepare_inputs_text_part_missing_text_key_does_not_crash():
    """L5: a text part without a 'text' key must not KeyError (500); it
    degrades to an empty string, mirroring the graceful image path."""
    import muse.modalities.chat_completion.runtimes.transformers_vlm as mod
    fake_processor = MagicMock()
    fake_processor.apply_chat_template = MagicMock(return_value="<rendered>")

    text, images = mod._prepare_inputs(
        [{"role": "user", "content": [{"type": "text"}]}],
        fake_processor,
    )
    assert text == "<rendered>"
    template_msgs = fake_processor.apply_chat_template.call_args.args[0]
    assert template_msgs[0]["content"] == [{"type": "text", "text": ""}]


def test_prepare_inputs_message_missing_role_does_not_crash():
    """L5: a message without a 'role' key must not KeyError (500)."""
    import muse.modalities.chat_completion.runtimes.transformers_vlm as mod
    fake_processor = MagicMock()
    fake_processor.apply_chat_template = MagicMock(return_value="<rendered>")

    # Both content shapes (string and list) must survive a missing role.
    mod._prepare_inputs([{"content": "hi"}], fake_processor)
    text, _ = mod._prepare_inputs(
        [{"content": [{"type": "text", "text": "hi"}]}], fake_processor,
    )
    assert text == "<rendered>"
    template_msgs = fake_processor.apply_chat_template.call_args.args[0]
    assert template_msgs[0]["role"] == "user"


def test_prepare_inputs_undecoded_image_url_raises():
    """Defensive: route layer must rewrite image_url to image. If it
    doesn't, the runtime raises so the bug surfaces clearly."""
    import muse.modalities.chat_completion.runtimes.transformers_vlm as mod
    fake_processor = MagicMock()
    with pytest.raises(ValueError, match="image_url part reached runtime"):
        mod._prepare_inputs(
            [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:..."}},
                ],
            }],
            fake_processor,
        )


def _wire_runtime(mod, decoded_text="hello world", token_count=10, prompt_len=5):
    """Install fake torch + AutoProcessor + AutoModelForImageTextToText.

    The processor returns inputs that have a .to(device) chain and an
    input_ids tensor with .shape[-1] == prompt_len. The model returns a
    generate() result with .shape[-1] == prompt_len + (token_count - prompt_len).
    """
    mod.torch = MagicMock()
    mod.torch.cuda.is_available.return_value = False
    mod.torch.backends = MagicMock(mps=None)

    processor = MagicMock()
    processor.apply_chat_template = MagicMock(return_value="<rendered>")
    encoded = MagicMock()
    encoded.to = MagicMock(return_value=encoded)
    encoded.__getitem__ = lambda self, k: _ids_tensor(prompt_len)
    processor.return_value = encoded
    processor.batch_decode = MagicMock(return_value=[decoded_text])
    tokenizer = MagicMock()
    processor.tokenizer = tokenizer

    proc_factory = MagicMock()
    proc_factory.from_pretrained = MagicMock(return_value=processor)
    mod.AutoProcessor = proc_factory

    model_obj = MagicMock()
    model_obj.to = MagicMock(return_value=model_obj)
    out_tensor = MagicMock()
    out_tensor.shape = MagicMock()
    out_tensor.shape.__getitem__ = MagicMock(return_value=token_count)
    out_tensor.__getitem__ = MagicMock(return_value=_ids_slice(token_count - prompt_len))
    model_obj.generate = MagicMock(return_value=out_tensor)

    model_factory = MagicMock()
    model_factory.from_pretrained = MagicMock(return_value=model_obj)
    mod.AutoModelForImageTextToText = model_factory
    mod.AutoModelForVision2Seq = None
    return processor, model_obj


def _ids_tensor(length):
    t = MagicMock()
    t.shape = MagicMock()
    t.shape.__getitem__ = MagicMock(return_value=length)
    return t


def _ids_slice(length):
    s = MagicMock()
    s.__len__ = MagicMock(return_value=length)
    return s


def test_cpu_device_coerces_fp16_default_to_fp32():
    """Finding 1 (High): fp16-on-CPU crashes at generate() with
    '"addmm_impl_cpu_" not implemented for Half'. The bundled default
    VLM (smolvlm-256m-instruct) declares device 'auto' and no dtype
    override, so on a CPU-only host it must load fp32, not fp16."""
    import muse.modalities.chat_completion.runtimes.transformers_vlm as mod
    _wire_runtime(mod)
    mod.HFVisionLanguageModel(
        model_id="m", hf_repo="x", device="cpu",
    )
    call_kwargs = mod.AutoModelForImageTextToText.from_pretrained.call_args.kwargs
    assert call_kwargs["torch_dtype"] == mod.torch.float32


def test_cuda_device_keeps_fp16_default():
    """Companion: a GPU host must still get fp16 by default (no
    regression to always-fp32)."""
    import muse.modalities.chat_completion.runtimes.transformers_vlm as mod
    _wire_runtime(mod)
    mod.torch.cuda.is_available.return_value = True
    mod.HFVisionLanguageModel(
        model_id="m", hf_repo="x", device="cuda",
    )
    call_kwargs = mod.AutoModelForImageTextToText.from_pretrained.call_args.kwargs
    assert call_kwargs["torch_dtype"] == mod.torch.float16


def test_chat_text_only_returns_chat_result():
    import muse.modalities.chat_completion.runtimes.transformers_vlm as mod
    processor, _ = _wire_runtime(mod, decoded_text="text reply")
    runtime = mod.HFVisionLanguageModel(
        model_id="vlm-test", hf_repo="any/vlm", device="cpu",
    )
    result = runtime.chat([{"role": "user", "content": "hi"}])
    assert result["object"] == "chat.completion"
    assert result["model"] == "vlm-test"
    assert result["choices"][0]["message"]["content"] == "text reply"
    assert result["choices"][0]["finish_reason"] == "stop"
    # Processor was called WITHOUT images=
    proc_kwargs = processor.call_args.kwargs
    assert "images" not in proc_kwargs


def test_chat_with_images_passes_them_to_processor():
    import muse.modalities.chat_completion.runtimes.transformers_vlm as mod
    processor, _ = _wire_runtime(mod)
    runtime = mod.HFVisionLanguageModel(
        model_id="vlm", hf_repo="x", device="cpu",
    )
    img = MagicMock(name="pil")
    runtime.chat([{
        "role": "user",
        "content": [
            {"type": "text", "text": "describe"},
            {"type": "image", "image": img},
        ],
    }])
    proc_kwargs = processor.call_args.kwargs
    assert proc_kwargs.get("images") == [img]


def test_chat_completion_tokens_excludes_prompt():
    """Regression: completion_tokens reports newly-generated tokens only."""
    import muse.modalities.chat_completion.runtimes.transformers_vlm as mod
    _wire_runtime(mod, prompt_len=7, token_count=20)
    runtime = mod.HFVisionLanguageModel(
        model_id="vlm", hf_repo="x", device="cpu",
    )
    result = runtime.chat([{"role": "user", "content": "x"}])
    assert result["usage"]["prompt_tokens"] == 7
    assert result["usage"]["completion_tokens"] == 13
    assert result["usage"]["total_tokens"] == 20


def test_chat_max_tokens_kwarg_overrides_constructor_default():
    import muse.modalities.chat_completion.runtimes.transformers_vlm as mod
    _, model_obj = _wire_runtime(mod)
    runtime = mod.HFVisionLanguageModel(
        model_id="m", hf_repo="x", device="cpu", max_new_tokens=300,
    )
    runtime.chat([{"role": "user", "content": "x"}], max_tokens=64)
    gen_kwargs = model_obj.generate.call_args.kwargs
    assert gen_kwargs["max_new_tokens"] == 64


def test_chat_reports_length_when_max_tokens_is_reached():
    import muse.modalities.chat_completion.runtimes.transformers_vlm as mod
    _wire_runtime(mod, prompt_len=5, token_count=13)
    runtime = mod.HFVisionLanguageModel(model_id="m", hf_repo="x", device="cpu")
    result = runtime.chat([{"role": "user", "content": "x"}], max_tokens=8)
    assert result["choices"][0]["finish_reason"] == "length"


@pytest.mark.parametrize("fields, expected", [
    ({}, {}),
    ({"temperature": 0}, {"do_sample": False}),
    ({"temperature": 0.7}, {"do_sample": True, "temperature": 0.7}),
    ({"top_p": 0.9}, {"do_sample": True, "top_p": 0.9}),
    ({"temperature": 0.5, "top_p": 0.9},
     {"do_sample": True, "temperature": 0.5, "top_p": 0.9}),
])
def test_sampling_fields_are_honoured(fields, expected):
    """generate() ignores temperature/top_p without do_sample; the runtime
    sets it from the request so the fields take effect."""
    import muse.modalities.chat_completion.runtimes.transformers_vlm as mod
    _, model_obj = _wire_runtime(mod)
    runtime = mod.HFVisionLanguageModel(model_id="m", hf_repo="x", device="cpu")
    runtime.chat([{"role": "user", "content": "x"}], **fields)
    gen_kwargs = model_obj.generate.call_args.kwargs
    gen_kwargs.pop("max_new_tokens")
    assert gen_kwargs == expected


def test_runtime_declares_the_fields_it_honours():
    import muse.modalities.chat_completion.runtimes.transformers_vlm as mod
    assert mod.HFVisionLanguageModel.request_fields == frozenset(
        {"max_tokens", "temperature", "top_p", "seed"},
    )


def test_supports_multi_image_flag_propagates():
    import muse.modalities.chat_completion.runtimes.transformers_vlm as mod
    _wire_runtime(mod)
    runtime = mod.HFVisionLanguageModel(
        model_id="m", hf_repo="x", device="cpu", supports_multi_image=True,
    )
    assert runtime.supports_multi_image is True


def test_chat_stream_yields_chunks_then_final_finish_reason():
    """An assistant-role delta first, then one chunk per token, then a final
    empty-delta chunk carrying finish_reason='stop'."""
    import muse.modalities.chat_completion.runtimes.transformers_vlm as mod
    _wire_runtime(mod)

    fake_streamer = MagicMock()
    fake_streamer.__iter__ = MagicMock(return_value=iter(["he", "llo", " world"]))
    streamer_factory = MagicMock(return_value=fake_streamer)
    mod.TextIteratorStreamer = streamer_factory

    runtime = mod.HFVisionLanguageModel(
        model_id="m", hf_repo="x", device="cpu",
    )
    chunks = list(runtime.chat_stream([{"role": "user", "content": "x"}]))
    assert len(chunks) == 5
    deltas = [c["choices"][0]["delta"] for c in chunks]
    assert deltas == [{"role": "assistant"}, {"content": "he"}, {"content": "llo"},
                      {"content": " world"}, {}]
    assert chunks[4]["choices"][0]["finish_reason"] == "stop"
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)


def test_chat_stream_calls_streamer_end_when_generate_raises():
    """Regression: if generate() raises, streamer.end() must still be called
    (in the finally block) so the consumer iterator doesn't deadlock."""
    import muse.modalities.chat_completion.runtimes.transformers_vlm as mod
    _wire_runtime(mod)

    fake_streamer = MagicMock()
    fake_streamer.__iter__ = MagicMock(return_value=iter([]))
    fake_streamer.end = MagicMock()
    streamer_factory = MagicMock(return_value=fake_streamer)
    mod.TextIteratorStreamer = streamer_factory

    runtime = mod.HFVisionLanguageModel(
        model_id="m", hf_repo="x", device="cpu",
    )
    # Make generate raise inside the daemon thread.
    runtime._model.generate = MagicMock(side_effect=RuntimeError("CUDA OOM"))

    # H6 fix: generate() exceptions now propagate through chat_stream.
    # The streamer.end() call in finally must still fire (no deadlock),
    # AND the exception must be re-raised after thread.join().
    with pytest.raises(RuntimeError, match="CUDA OOM"):
        list(runtime.chat_stream([{"role": "user", "content": "x"}]))
    fake_streamer.end.assert_called()


def test_chat_stream_generate_exception_propagates_not_swallowed():
    """H6 regression guard: generate() failures must propagate through
    chat_stream as exceptions, not silently produce a truncated response.

    On transformers 4.36-4.39, TextIteratorStreamer.__iter__ does NOT
    re-raise stored exceptions; the explicit exc_holder pattern ensures
    propagation on all supported versions.
    """
    import muse.modalities.chat_completion.runtimes.transformers_vlm as mod
    _wire_runtime(mod)

    # Streamer yields one token before generate raises in the background;
    # simulates a mid-stream failure.
    fake_streamer = MagicMock()
    tokens_iter = iter(["partial-token"])
    fake_streamer.__iter__ = MagicMock(return_value=tokens_iter)
    fake_streamer.end = MagicMock()
    mod.TextIteratorStreamer = MagicMock(return_value=fake_streamer)

    runtime = mod.HFVisionLanguageModel(
        model_id="m", hf_repo="x", device="cpu",
    )
    runtime._model.generate = MagicMock(
        side_effect=RuntimeError("GPU out of memory")
    )

    with pytest.raises(RuntimeError, match="GPU out of memory"):
        list(runtime.chat_stream([{"role": "user", "content": "x"}]))
    # streamer.end() must still have been called (no deadlock).
    fake_streamer.end.assert_called()


def test_chat_stream_thread_is_daemon():
    """Regression: the generate thread must be daemon=True so it doesn't
    prevent interpreter shutdown on consumer abandonment."""
    import muse.modalities.chat_completion.runtimes.transformers_vlm as mod
    _wire_runtime(mod)

    captured_threads: list = []
    original_thread_class = mod.threading.Thread

    class CapturingThread(original_thread_class):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            captured_threads.append(self)

    fake_streamer = MagicMock()
    fake_streamer.__iter__ = MagicMock(return_value=iter(["hi"]))
    mod.TextIteratorStreamer = MagicMock(return_value=fake_streamer)

    mod.threading.Thread = CapturingThread
    try:
        runtime = mod.HFVisionLanguageModel(
            model_id="m", hf_repo="x", device="cpu",
        )
        list(runtime.chat_stream([{"role": "user", "content": "x"}]))
    finally:
        mod.threading.Thread = original_thread_class

    assert captured_threads, "expected at least one Thread to be created"
    assert all(t.daemon for t in captured_threads), (
        "chat_stream's generate thread must be daemon=True"
    )


class _QueueStreamer:
    """Minimal TextIteratorStreamer stand-in fed by the fake generate()."""

    def __init__(self, *args, **kwargs):
        import queue
        self._q = queue.Queue()
        self.ended = False

    def put_token(self, token):
        self._q.put(token)

    def end(self):
        self.ended = True
        self._q.put(None)

    def __iter__(self):
        while True:
            item = self._q.get()
            if item is None:
                return
            yield item


def _endless_generate(streamers, generate_running, finished):
    import time

    def _generate(**kwargs):
        streamer = kwargs["streamer"]
        streamers.append(streamer)
        criteria = kwargs["stopping_criteria"]
        generate_running.set()
        try:
            for _ in range(10_000):
                if any(bool(c(_ids_tensor(1), None)) for c in criteria):
                    return
                streamer.put_token("tok")
                time.sleep(0.001)
        finally:
            finished.set()
    return _generate


def test_chat_stream_close_stops_and_joins_generate():
    """I1: closing the stream (client disconnect) must stop generate() and
    wait for it, so the route never releases the inference lock while the
    model is still generating."""
    import threading
    import muse.modalities.chat_completion.runtimes.transformers_vlm as mod
    _wire_runtime(mod)
    mod.torch.full = lambda size, value, **kw: value
    mod.TextIteratorStreamer = _QueueStreamer

    runtime = mod.HFVisionLanguageModel(model_id="m", hf_repo="x", device="cpu")
    streamers: list = []
    running, finished = threading.Event(), threading.Event()
    runtime._model.generate = _endless_generate(streamers, running, finished)

    stream = runtime.chat_stream([{"role": "user", "content": "x"}])
    next(stream)
    next(stream)
    stream.close()
    assert finished.is_set(), "generate() was still running after close()"


def test_chat_stream_first_delta_carries_assistant_role():
    import muse.modalities.chat_completion.runtimes.transformers_vlm as mod
    _wire_runtime(mod)
    fake_streamer = MagicMock()
    fake_streamer.__iter__ = MagicMock(return_value=iter(["hi"]))
    mod.TextIteratorStreamer = MagicMock(return_value=fake_streamer)
    runtime = mod.HFVisionLanguageModel(model_id="m", hf_repo="x", device="cpu")
    chunks = list(runtime.chat_stream([{"role": "user", "content": "x"}]))
    assert [c["choices"][0]["delta"] for c in chunks] == [
        {"role": "assistant"}, {"content": "hi"}, {},
    ]


def test_seed_does_not_leak_into_global_rng():
    """A per-request seed must not reseed the process-global RNG for good."""
    import muse.modalities.chat_completion.runtimes.transformers_vlm as mod
    _wire_runtime(mod)
    runtime = mod.HFVisionLanguageModel(model_id="m", hf_repo="x", device="cpu")
    runtime.chat([{"role": "user", "content": "x"}], seed=7)
    mod.torch.random.fork_rng.assert_called()
    mod.torch.manual_seed.assert_called_with(7)
