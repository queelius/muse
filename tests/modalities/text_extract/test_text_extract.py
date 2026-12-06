"""Unit tests for the ``text/extract`` modality (protocol, codec, routes, runtime, client)."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from muse.core.registry import ModalityRegistry
from muse.core.server import create_app
from muse.modalities import text_extract
from muse.modalities.text_extract.client import TextExtractClient
from muse.modalities.text_extract.codec import (
    apply_redactions,
    encode_extract_result,
    encode_redact_result,
    resolve_non_overlapping_spans,
)
from muse.modalities.text_extract.protocol import (
    DEFAULT_ENTITY_LABELS,
    DEFAULT_PII_LABELS,
    ExtractedEntity,
    ExtractionResult,
    TextExtractModel,
)
from muse.modalities.text_extract.runtimes import gliner as gliner_mod


class FakeExtractModel:
    """In-memory fake satisfying ``TextExtractModel`` without loading weights."""

    model_id = "fake-extractor"

    def __init__(self, entities: list[ExtractedEntity] | None = None) -> None:
        self._entities = list(entities) if entities is not None else []
        self.calls: list[dict[str, Any]] = []

    def extract(
        self,
        text: str,
        labels: list[str],
        *,
        threshold: float = 0.5,
        flat_ner: bool = True,
    ) -> ExtractionResult:
        self.calls.append(
            {
                "text": text,
                "labels": list(labels),
                "threshold": threshold,
                "flat_ner": flat_ner,
            }
        )
        return ExtractionResult(
            entities=list(self._entities),
            model_id=self.model_id,
            elapsed_ms=12,
            metadata={"chunks": 1, "device": "cpu"},
        )


def _make_client(model: FakeExtractModel) -> TestClient:
    reg = ModalityRegistry()
    reg.register(text_extract.MODALITY, model)
    app = create_app(
        registry=reg,
        routers={text_extract.MODALITY: text_extract.build_router(reg)},
    )
    return TestClient(app)


def test_modality_exports_and_protocol() -> None:
    assert text_extract.MODALITY == "text/extract"
    assert set(text_extract.MODEL_OPTIONAL_PATHS) == {
        "/v1/text/extract",
        "/v1/text/redact",
    }
    paths = [r["path"] for r in text_extract.DISCOVERY["routes"]]
    assert paths == ["/v1/text/extract", "/v1/text/redact"]
    fake = FakeExtractModel()
    assert isinstance(fake, TextExtractModel)
    probe_result = text_extract.PROBE_DEFAULTS["call"](fake)
    assert isinstance(probe_result, ExtractionResult)
    assert fake.calls[-1]["labels"] == ["person", "email", "location"]


def test_codec_resolve_non_overlapping_and_redaction_styles() -> None:
    text = "Contact Dr. Jane Smith at jane@example.com or 555-0199."
    # Overlapping spans: "Dr. Jane Smith" (0.95) overlaps "Jane Smith" (0.85)
    entities = [
        ExtractedEntity(text="Jane Smith", label="person", start=12, end=22, score=0.85),
        ExtractedEntity(text="Dr. Jane Smith", label="person", start=8, end=22, score=0.95),
        ExtractedEntity(text="jane@example.com", label="email", start=26, end=42, score=0.99),
        ExtractedEntity(text="555-0199", label="phone number", start=46, end=54, score=0.91),
    ]
    resolved = resolve_non_overlapping_spans(entities)
    assert [e.text for e in resolved] == ["Dr. Jane Smith", "jane@example.com", "555-0199"]

    redacted_label, applied = apply_redactions(text, entities, replacement="[{LABEL}]")
    assert redacted_label == "Contact [PERSON] at [EMAIL] or [PHONE_NUMBER]."
    assert len(applied) == 3

    redacted_fixed, _ = apply_redactions(text, entities, replacement="[REDACTED]")
    assert redacted_fixed == "Contact [REDACTED] at [REDACTED] or [REDACTED]."

    redacted_mask, _ = apply_redactions(text, entities, replacement="mask")
    assert redacted_mask == (
        f"Contact {'*' * len('Dr. Jane Smith')} at {'*' * len('jane@example.com')} "
        f"or {'*' * len('555-0199')}."
    )


def test_codec_encode_shapes() -> None:
    ent = ExtractedEntity(text="Alice", label="person", start=0, end=5, score=0.98765)
    res = ExtractionResult(entities=[ent], model_id="m1", elapsed_ms=7, metadata={"chunks": 1})
    ext_body = encode_extract_result(res)
    assert ext_body["object"] == "text.extract"
    assert ext_body["id"].startswith("ext-")
    assert ext_body["count"] == 1
    assert ext_body["entities"][0]["score"] == 0.9877

    red_body = encode_redact_result(
        redacted_text="[PERSON] left.",
        redacted_entities=[ent],
        result=res,
    )
    assert red_body["object"] == "text.redact"
    assert red_body["id"].startswith("redact-")
    assert red_body["redacted_count"] == 1
    assert red_body["redacted_text"] == "[PERSON] left."


def test_route_extract_defaults_and_custom_params() -> None:
    text = "Alice works at Acme Corp in Boston."
    fake = FakeExtractModel(
        [
            ExtractedEntity("Alice", "person", 0, 5, 0.96),
            ExtractedEntity("Acme Corp", "organization", 15, 24, 0.93),
        ]
    )
    client = _make_client(fake)

    # Default labels & model optional
    resp = client.post("/v1/text/extract", json={"text": text})
    assert resp.status_code == 200
    body = resp.json()
    assert body["model"] == "fake-extractor"
    assert body["count"] == 2
    assert fake.calls[0]["labels"] == list(DEFAULT_ENTITY_LABELS)
    assert fake.calls[0]["threshold"] == 0.5
    assert fake.calls[0]["flat_ner"] is True

    # Custom labels (with whitespace & duplicates), threshold, flat_ner=False
    resp2 = client.post(
        "/v1/text/extract",
        json={
            "text": text,
            "labels": [" person ", "organization", "person", ""],
            "threshold": 0.7,
            "flat_ner": False,
            "model": "fake-extractor",
        },
    )
    assert resp2.status_code == 200
    assert fake.calls[1]["labels"] == ["person", "organization"]
    assert fake.calls[1]["threshold"] == 0.7
    assert fake.calls[1]["flat_ner"] is False


def test_route_extract_validation_errors() -> None:
    client = _make_client(FakeExtractModel())

    # Empty labels list
    r1 = client.post("/v1/text/extract", json={"text": "hello", "labels": []})
    assert r1.status_code == 400
    assert r1.json()["error"]["code"] == "invalid_parameter"

    # Too many labels (>64)
    r2 = client.post(
        "/v1/text/extract",
        json={"text": "hello", "labels": [f"lbl_{i}" for i in range(65)]},
    )
    assert r2.status_code == 400
    assert r2.json()["error"]["code"] == "invalid_parameter"

    # Unknown model -> OpenAI-shaped 404
    r3 = client.post(
        "/v1/text/extract",
        json={"text": "hello", "model": "does-not-exist"},
    )
    assert r3.status_code == 404
    assert r3.json()["error"]["code"] == "model_not_found"


def test_route_redact_defaults_and_templates() -> None:
    text = "Email Jane Smith at jane@example.com."
    fake = FakeExtractModel(
        [
            ExtractedEntity("Jane Smith", "person", 6, 16, 0.94),
            ExtractedEntity("jane@example.com", "email", 20, 36, 0.99),
        ]
    )
    client = _make_client(fake)

    resp = client.post("/v1/text/redact", json={"text": text})
    assert resp.status_code == 200
    body = resp.json()
    assert body["object"] == "text.redact"
    assert body["model"] == "fake-extractor"
    assert body["redacted_text"] == "Email [PERSON] at [EMAIL]."
    assert body["redacted_count"] == 2
    assert fake.calls[0]["labels"] == list(DEFAULT_PII_LABELS)

    resp_mask = client.post(
        "/v1/text/redact",
        json={"text": text, "replacement": "mask", "labels": ["email"]},
    )
    assert resp_mask.status_code == 200
    assert fake.calls[1]["labels"] == ["email"]
    assert "****************" in resp_mask.json()["redacted_text"]


def test_gliner_chunking_offset_remapping_and_dedup(monkeypatch: pytest.MonkeyPatch) -> None:
    # Build a multi-chunk text with a repeated entity near the boundary.
    part_a = ("alpha beta gamma " * 25).strip()  # ~425 chars
    needle = "Alice Example"
    part_b = ("delta epsilon zeta " * 25).strip()
    full_text = f"{part_a} {needle} {part_b}"
    needle_start = full_text.index(needle)
    needle_end = needle_start + len(needle)

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
    )

    class _FakeInnerModel:
        def __init__(self) -> None:
            self.moved_to: str | None = None
            self.eval_called = False
            self.chunk_calls = 0

        def to(self, device: str) -> "_FakeInnerModel":
            self.moved_to = device
            return self

        def eval(self) -> "_FakeInnerModel":
            self.eval_called = True
            return self

        def predict_entities(
            self,
            chunk: str,
            labels: list[str],
            *,
            threshold: float = 0.5,
            flat_ner: bool = True,
        ) -> list[dict[str, Any]]:
            self.chunk_calls += 1
            idx = chunk.find(needle)
            if idx == -1:
                return []
            # Return higher score on second chunk if overlapping to test dedup keeps max score.
            score = 0.80 + 0.05 * self.chunk_calls
            return [{"text": needle, "label": "person", "start": idx, "end": idx + len(needle), "score": score}]

    inner = _FakeInnerModel()
    from_pretrained_calls: list[tuple[str, dict[str, Any]]] = []

    class _FakeGLiNER:
        @staticmethod
        def from_pretrained(src: str, **kwargs: Any) -> _FakeInnerModel:
            from_pretrained_calls.append((src, kwargs))
            # Simulate offline miss on first call when local_files_only=True
            if kwargs.get("local_files_only") is True:
                raise OSError("tokenizer not cached yet")
            return inner

    monkeypatch.setattr(gliner_mod, "torch", fake_torch)
    monkeypatch.setattr(gliner_mod, "GLiNER", _FakeGLiNER)

    model = gliner_mod.GlinerExtractModel(
        hf_repo="urchade/gliner_multi_pii-v1",
        local_dir="/tmp/fake-gliner-dir",
        device="auto",
        model_id="gliner-multi-pii",
        chunk_chars=400,
    )
    assert inner.moved_to == "cpu"
    assert inner.eval_called is True
    assert len(from_pretrained_calls) == 2
    assert from_pretrained_calls[0][1]["local_files_only"] is True
    assert from_pretrained_calls[1][1]["local_files_only"] is False

    res = model.extract(full_text, ["person"])
    assert res.metadata["chunks"] > 1
    assert len(res.entities) == 1
    ent = res.entities[0]
    assert ent.text == needle
    assert ent.start == needle_start
    assert ent.end == needle_end
    assert full_text[ent.start : ent.end] == needle

    # Empty/whitespace input short-circuits cleanly
    empty_res = model.extract("   \n ", ["person"])
    assert empty_res.entities == []
    assert empty_res.metadata["chunks"] == 0


def test_text_extract_client(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    def _fake_post(url: str, *, json: dict[str, Any], timeout: float) -> Any:
        calls.append((url, json))
        resp = MagicMock()
        resp.json.return_value = {"ok": True, "url": url}
        return resp

    monkeypatch.setattr("muse.modalities.text_extract.client.requests.post", _fake_post)
    cli = TextExtractClient("http://127.0.0.1:8000")
    out1 = cli.extract("Hello Alice", labels=["person"], threshold=0.6)
    out2 = cli.redact("Hello Alice", replacement="[REDACTED]")
    assert out1["ok"] is True
    assert out2["ok"] is True
    assert calls[0][0] == "http://127.0.0.1:8000/v1/text/extract"
    assert calls[0][1]["labels"] == ["person"]
    assert calls[1][0] == "http://127.0.0.1:8000/v1/text/redact"
    assert calls[1][1]["replacement"] == "[REDACTED]"
