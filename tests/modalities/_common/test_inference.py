"""Tests for muse.modalities._common.inference (text caps, offload_call, produce_each, OOM propagation)."""
from __future__ import annotations

import asyncio
import io
import threading
import wave
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from muse.core.registry import ModalityRegistry
from muse.core.server import create_app, is_cuda_oom
from muse.modalities._common.inference import (
    check_text_batch, offload_call, produce_each,
)


def _tiny_png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (120, 80, 40)).save(buf, format="PNG")
    return buf.getvalue()


def _tiny_wav() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 1600)
    return buf.getvalue()


def test_check_text_batch_names_the_env_knob(monkeypatch):
    monkeypatch.setenv("MUSE_MODERATIONS_MAX_BATCH", "2")
    response = check_text_batch(
        ["a", "b", "c"],
        max_batch_key="limits.moderations_max_batch",
        max_chars_key="limits.moderations_max_chars_per_item",
    )
    assert response.status_code == 400
    assert "MUSE_MODERATIONS_MAX_BATCH=2" in response.body.decode()


@pytest.mark.parametrize("env", [
    "MUSE_MODERATIONS_MAX_BATCH", "MUSE_MODERATIONS_MAX_CHARS_PER_ITEM",
])
def test_zero_cap_falls_back_to_default(monkeypatch, env):
    """R7: 0 is not "reject everything"; it falls back to the default."""
    monkeypatch.setenv(env, "0")
    assert check_text_batch(
        ["hello"],
        max_batch_key="limits.moderations_max_batch",
        max_chars_key="limits.moderations_max_chars_per_item",
    ) is None


def _result():
    return SimpleNamespace(image=MagicMock(), frames=[MagicMock(), MagicMock()])


def test_produce_each_encodes_then_closes_every_result():
    results = []

    def produce(i):
        results.append(_result())
        return results[-1]

    out = produce_each(3, produce, lambda r: id(r), lock=threading.Lock())
    assert out == [id(r) for r in results]
    for r in results:
        r.image.close.assert_called_once_with()
        for frame in r.frames:
            frame.close.assert_called_once_with()


def test_produce_each_closes_the_result_whose_encode_failed():
    r = _result()

    def encode(_r):
        raise RuntimeError("encode failed")

    with pytest.raises(RuntimeError):
        produce_each(2, lambda i: r, encode, lock=threading.Lock())
    r.image.close.assert_called_once_with()


def test_produce_each_stops_once_stop_is_set():
    stop = threading.Event()
    calls = []

    def produce(i):
        calls.append(i)
        stop.set()
        return _result()

    out = produce_each(4, produce, lambda r: r, lock=threading.Lock(), stop=stop)
    assert calls == [0]
    assert len(out) == 1


async def test_offload_call_runs_off_loop_holds_lock_and_closes_inputs():
    lock = threading.Lock()
    image = MagicMock()

    def call():
        with pytest.raises(RuntimeError):
            asyncio.get_running_loop()
        assert lock.locked()
        image.close.assert_not_called()
        return "ok"

    assert await offload_call(call, lock=lock, inputs=[image]) == "ok"
    image.close.assert_called_once_with()


async def test_offload_call_cancel_sets_stop_and_defers_input_cleanup():
    started = threading.Event()
    release = threading.Event()
    stop = threading.Event()
    image = MagicMock()

    def call():
        started.set()
        assert release.wait(timeout=5)
        image.close.assert_not_called()

    task = asyncio.create_task(offload_call(call, inputs=[image], stop=stop))
    await asyncio.to_thread(started.wait, 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert stop.is_set()
    image.close.assert_not_called()
    release.set()
    for _ in range(100):
        if image.close.called:
            break
        await asyncio.sleep(0.01)
    image.close.assert_called_once_with()


@pytest.mark.parametrize("exc", [
    RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"),
    RuntimeError("HIP out of memory"),
    RuntimeError("CUBLAS_STATUS_ALLOC_FAILED when calling cublasCreate"),
])
async def test_offload_call_propagates_cuda_oom_and_releases_resources(exc):
    assert is_cuda_oom(exc) is True
    lock = threading.Lock()
    image = MagicMock()

    def _oom():
        raise exc

    with pytest.raises(RuntimeError) as exc_info:
        await offload_call(_oom, lock=lock, inputs=[image])
    assert exc_info.value is exc
    assert not lock.locked()
    image.close.assert_called_once_with()


def _oom_error() -> RuntimeError:
    return RuntimeError("CUDA out of memory. Tried to allocate 1.00 GiB")


def _oom_route_cases():
    from muse.modalities.audio_alignment.routes import build_router as align_router
    from muse.modalities.audio_classification.routes import build_router as acls_router
    from muse.modalities.audio_diarization.routes import build_router as diar_router
    from muse.modalities.audio_embedding.routes import build_router as aemb_router
    from muse.modalities.audio_generation.routes import build_router as agen_router
    from muse.modalities.audio_process.routes import build_router as aproc_router
    from muse.modalities.audio_quality.routes import build_router as aqual_router
    from muse.modalities.audio_separation.routes import build_router as asep_router
    from muse.modalities.audio_transcription.routes import build_router as asr_router
    from muse.modalities.decision_evaluation.routes import build_router as dec_router
    from muse.modalities.embedding_text.routes import build_router as temb_router
    from muse.modalities.image_inpaint.routes import build_router as inp_router
    from muse.modalities.image_matting.routes import build_router as mat_router
    from muse.modalities.image_pixelart.routes import build_router as pix_router
    from muse.modalities.text_classification.routes import build_router as tcls_router
    from muse.modalities.text_rerank.routes import build_router as rerank_router
    from muse.modalities.text_summarization.routes import build_router as sum_router
    from muse.modalities.text_translation.routes import build_router as trans_router

    wav = _tiny_wav()
    png = _tiny_png()

    def _backend(method: str, *, extra=None):
        b = MagicMock()
        b.model_id = "oom-model"
        getattr(b, method).side_effect = _oom_error()
        if extra:
            for k, v in extra.items():
                setattr(b, k, v)
        return b

    return [
        pytest.param(
            "audio/alignment", align_router, _backend("align"), {},
            "/v1/audio/alignments",
            {"files": {"file": ("a.wav", wav, "audio/wav")}, "data": {"text": "hello"}},
            id="audio_alignment",
        ),
        pytest.param(
            "audio/quality", aqual_router, _backend("assess"), {},
            "/v1/audio/quality",
            {"files": {"file": ("a.wav", wav, "audio/wav")}},
            id="audio_quality",
        ),
        pytest.param(
            "audio/classification", acls_router, _backend("classify"), {},
            "/v1/audio/classifications",
            {"files": {"file": ("a.wav", wav, "audio/wav")}},
            id="audio_classification",
        ),
        pytest.param(
            "audio/diarization", diar_router, _backend("diarize"), {},
            "/v1/audio/diarize",
            {"files": {"file": ("a.wav", wav, "audio/wav")}},
            id="audio_diarization",
        ),
        pytest.param(
            "audio/embedding", aemb_router, _backend("embed"), {},
            "/v1/audio/embeddings",
            {"files": {"file": ("a.wav", wav, "audio/wav")}},
            id="audio_embedding",
        ),
        pytest.param(
            "audio/generation", agen_router, _backend("generate"), {},
            "/v1/audio/music",
            {"json": {"prompt": "ambient"}},
            id="audio_generation",
        ),
        pytest.param(
            "audio/process", aproc_router, _backend("process"), {},
            "/v1/audio/process",
            {"files": {"file": ("a.wav", wav, "audio/wav")}},
            id="audio_process",
        ),
        pytest.param(
            "audio/separation", asep_router, _backend("separate"), {},
            "/v1/audio/separate",
            {"files": {"file": ("a.wav", wav, "audio/wav")}},
            id="audio_separation",
        ),
        pytest.param(
            "audio/transcription", asr_router, _backend("transcribe"), {},
            "/v1/audio/transcriptions",
            {"files": {"file": ("a.wav", wav, "audio/wav")}, "data": {"model": "oom-model"}},
            id="audio_transcription",
        ),
        pytest.param(
            "decision/evaluation", dec_router,
            _backend("evaluate", extra={"usable": True, "prepare": MagicMock(return_value="p")}),
            {},
            "/v1/systemone",
            {"json": {
                "model": "oom-model",
                "state": "ctx",
                "questions": {"q": {"type": "noul", "instructions": "is it?"}},
            }},
            id="decision_evaluation",
        ),
        pytest.param(
            "embedding/text", temb_router, _backend("embed"), {},
            "/v1/embeddings",
            {"json": {"input": "hello"}},
            id="embedding_text",
        ),
        pytest.param(
            "image/inpaint", inp_router, _backend("inpaint"), {},
            "/v1/images/inpaint",
            {"files": {"image": ("a.png", png, "image/png"), "mask": ("m.png", png, "image/png")}},
            id="image_inpaint",
        ),
        pytest.param(
            "image/matting", mat_router, _backend("matte"), {},
            "/v1/images/matting",
            {"files": {"image": ("a.png", png, "image/png")}},
            id="image_matting",
        ),
        pytest.param(
            "image/pixelart", pix_router, _backend("pixelize"), {},
            "/v1/images/pixelize",
            {"files": {"image": ("a.png", png, "image/png")}},
            id="image_pixelart",
        ),
        pytest.param(
            "text/classification", tcls_router, _backend("classify"),
            {"supports_classification": True},
            "/v1/moderations",
            {"json": {"input": "hello"}},
            id="text_classification",
        ),
        pytest.param(
            "text/rerank", rerank_router, _backend("rerank"), {},
            "/v1/rerank",
            {"json": {"query": "q", "documents": ["doc"]}},
            id="text_rerank",
        ),
        pytest.param(
            "text/summarization", sum_router, _backend("summarize"), {},
            "/v1/summarize",
            {"json": {"text": "hello world"}},
            id="text_summarization",
        ),
        pytest.param(
            "text/translation", trans_router,
            _backend("translate", extra={"supported_languages": lambda: {"en": ["es"]}}),
            {},
            "/v1/translate",
            {"json": {"q": "hello", "source": "en", "target": "es"}},
            id="text_translation",
        ),
    ]


@pytest.mark.parametrize(
    "modality,build_router_fn,backend,caps,path,request_kwargs",
    _oom_route_cases(),
)
def test_modality_route_propagates_cuda_oom_as_503(
    modality, build_router_fn, backend, caps, path, request_kwargs,
):
    reg = ModalityRegistry()
    reg.register(
        modality, backend,
        manifest={"model_id": backend.model_id, "modality": modality, "capabilities": caps},
    )
    app = create_app(registry=reg, routers={modality: build_router_fn(reg)})
    client = TestClient(app, raise_server_exceptions=False)
    r = client.post(path, **request_kwargs)
    assert r.status_code == 503, r.text
    err = r.json()["error"]
    assert err["code"] == "cuda_oom"
    assert err["retryable"] is True
    assert err["type"] == "server_error"
