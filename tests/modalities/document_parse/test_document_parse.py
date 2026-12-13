"""Tests for the document/parse modality (protocol, codec, routes, client, runtimes)."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from muse.core.registry import ModalityRegistry
from muse.core.server import create_app
from muse.modalities import document_parse
from muse.modalities.document_parse.codec import (
    encode_parse_result,
    minimal_probe_pdf,
    validate_pdf_bytes,
)
from muse.modalities.document_parse.protocol import (
    DocumentParseModel,
    DocumentParseResult,
    InvalidDocumentError,
)
from muse.modalities.document_parse.routes import build_router
from muse.modalities.document_parse.runtimes import docling as docling_rt
from muse.modalities.document_parse.runtimes import pymupdf as pymupdf_rt


class _FakeParser:
    def __init__(self, model_id: str = "fake-parser"):
        self.model_id = model_id
        self.calls: list[dict] = []

    def parse(
        self,
        document: bytes,
        *,
        filename: str = "document.pdf",
        output_format: str = "markdown",
        ocr: bool | None = None,
        formula_enrichment: bool | None = None,
        max_pages: int | None = None,
    ) -> DocumentParseResult:
        self.calls.append({
            "size": len(document),
            "filename": filename,
            "output_format": output_format,
            "ocr": ocr,
            "formula_enrichment": formula_enrichment,
            "max_pages": max_pages,
        })
        if max_pages is not None and max_pages < 2:
            raise InvalidDocumentError("PDF has 2 pages, exceeding max_pages=1")
        return DocumentParseResult(
            markdown="# Title\n\nBody text.\n",
            text="Title\n\nBody text.\n",
            page_count=2,
            model_id=self.model_id,
            elapsed_ms=42,
            metadata={"filename": filename, "tables_detected": 1},
        )


def _client_with_fake(fake: _FakeParser | None = None):
    reg = ModalityRegistry()
    model = fake or _FakeParser()
    reg.register(document_parse.MODALITY, model)
    app = create_app(registry=reg, routers={document_parse.MODALITY: build_router(reg)})
    return TestClient(app), model


def test_protocol_and_discovery_exports():
    fake = _FakeParser()
    assert isinstance(fake, DocumentParseModel)
    assert document_parse.MODALITY == "document/parse"
    assert "/v1/documents/parse" in document_parse.MODEL_OPTIONAL_PATHS
    assert document_parse.DISCOVERY["routes"][0]["mcp_tool"] == "muse_parse_document"
    res = document_parse.PROBE_DEFAULTS["call"](fake)
    assert res.page_count == 2


def test_minimal_probe_pdf_validates():
    pdf = minimal_probe_pdf("Hello world")
    validate_pdf_bytes(pdf)
    assert pdf.startswith(b"%PDF-1.4")
    with pytest.raises(InvalidDocumentError):
        validate_pdf_bytes(b"not a pdf at all")


def test_route_parse_markdown_and_options():
    client, model = _client_with_fake()
    pdf = minimal_probe_pdf()
    resp = client.post(
        "/v1/documents/parse",
        files={"file": ("paper.pdf", pdf, "application/pdf")},
        data={
            "model": "fake-parser",
            "output_format": "markdown",
            "ocr": "true",
            "formula_enrichment": "false",
            "max_pages": "10",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["object"] == "document.parse"
    assert body["model"] == "fake-parser"
    assert body["format"] == "markdown"
    assert body["page_count"] == 2
    assert body["markdown"].startswith("# Title")
    assert model.calls[0] == {
        "size": len(pdf),
        "filename": "paper.pdf",
        "output_format": "markdown",
        "ocr": True,
        "formula_enrichment": False,
        "max_pages": 10,
    }


def test_route_parse_text_format_includes_text_field():
    client, _ = _client_with_fake()
    resp = client.post(
        "/v1/documents/parse",
        files={"file": ("paper.pdf", minimal_probe_pdf(), "application/pdf")},
        data={"output_format": "text"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["format"] == "text"
    assert body["text"] == "Title\n\nBody text.\n"


def test_route_rejects_bad_pdf_and_invalid_params():
    client, _ = _client_with_fake()
    # Non-PDF bytes
    r1 = client.post(
        "/v1/documents/parse",
        files={"file": ("bad.txt", b"hello world text", "text/plain")},
    )
    assert r1.status_code == 400
    assert r1.json()["error"]["code"] == "invalid_document"

    # Invalid output_format
    r2 = client.post(
        "/v1/documents/parse",
        files={"file": ("paper.pdf", minimal_probe_pdf(), "application/pdf")},
        data={"output_format": "docx"},
    )
    assert r2.status_code == 400
    assert r2.json()["error"]["code"] == "invalid_parameter"

    # Backend InvalidDocumentError (e.g. max_pages exceeded) -> 400
    r3 = client.post(
        "/v1/documents/parse",
        files={"file": ("paper.pdf", minimal_probe_pdf(), "application/pdf")},
        data={"max_pages": "1"},
    )
    assert r3.status_code == 400
    assert r3.json()["error"]["code"] == "invalid_document"


def test_document_limit_uses_registry_and_env_precedence(tmp_path, monkeypatch):
    from muse.core import config
    from muse.modalities.document_parse.codec import max_document_bytes

    path = tmp_path / "config.yaml"
    path.write_text("limits:\n  document_input_max_bytes: 4096\n")
    monkeypatch.setenv("MUSE_CONFIG", str(path))
    monkeypatch.delenv("MUSE_DOCUMENT_INPUT_MAX_BYTES", raising=False)
    config.reset_config()
    assert max_document_bytes() == 4096
    monkeypatch.setenv("MUSE_DOCUMENT_INPUT_MAX_BYTES", "512")
    assert max_document_bytes() == 512


@pytest.mark.parametrize("invalid", ["0", "-10", "not-bytes"])
def test_invalid_document_limit_keeps_safe_default(monkeypatch, invalid):
    from muse.modalities.document_parse.codec import max_document_bytes

    monkeypatch.setenv("MUSE_DOCUMENT_INPUT_MAX_BYTES", invalid)
    assert max_document_bytes() == 50 * 1024**2


def test_route_payload_too_large(monkeypatch):
    monkeypatch.setenv("MUSE_DOCUMENT_INPUT_MAX_BYTES", "64")
    client, _ = _client_with_fake()
    resp = client.post(
        "/v1/documents/parse",
        files={"file": ("big.pdf", minimal_probe_pdf(), "application/pdf")},
    )
    assert resp.status_code == 413
    assert resp.json()["error"]["code"] == "payload_too_large"


def test_default_page_limit_applies_when_client_omits_it(monkeypatch):
    monkeypatch.setenv("MUSE_DOCUMENT_MAX_PAGES", "1")
    client, backend = _client_with_fake()
    result = client.post("/v1/documents/parse", files={
        "file": ("paper.pdf", minimal_probe_pdf(), "application/pdf"),
    })
    assert backend.calls[0]["max_pages"] == 1
    assert result.status_code == 400
    assert result.json()["error"]["code"] == "invalid_document"


def test_docling_runtime_mocked_parse(monkeypatch):
    fake_doc = MagicMock()
    fake_doc.export_to_markdown.return_value = "# Paper\n\n$$E = mc^2$$"
    fake_doc.export_to_text.return_value = "Paper\nE = mc^2"
    fake_doc.export_to_dict.return_value = {"schema": "docling"}
    fake_doc.pages = [1, 2]

    fake_converter = MagicMock()
    fake_converter.convert.return_value = SimpleNamespace(document=fake_doc)
    fake_converter_cls = MagicMock(return_value=fake_converter)

    fake_opts = SimpleNamespace(
        do_table_structure=False, do_ocr=True, do_formula_enrichment=False,
    )
    monkeypatch.setattr(docling_rt, "torch", MagicMock(cuda=SimpleNamespace(is_available=lambda: False)))
    monkeypatch.setattr(docling_rt, "pymupdf", None)
    monkeypatch.setattr(docling_rt, "_inspect_pdf_metadata", lambda _document: (None, {}))
    monkeypatch.setattr(docling_rt, "docling_converter_cls", fake_converter_cls)
    monkeypatch.setattr(docling_rt, "docling_input_format", SimpleNamespace(PDF="pdf"))
    monkeypatch.setattr(docling_rt, "docling_pdf_options_cls", lambda: fake_opts)
    monkeypatch.setattr(docling_rt, "docling_pdf_format_option_cls", lambda **kw: kw)
    monkeypatch.setattr(docling_rt, "docling_accel_options_cls", None)

    model = docling_rt.DoclingParseModel(model_id="docling-pdf", device="cpu")
    res = model.parse(minimal_probe_pdf(), filename="paper.pdf", output_format="json", max_pages=5)
    assert fake_converter.convert.call_args.kwargs == {"max_num_pages": 5}
    assert res.model_id == "docling-pdf"
    assert res.page_count == 2
    assert "$$E = mc^2$$" in res.markdown
    assert res.metadata["document"] == {"schema": "docling"}
    assert res.metadata["formula_enrichment"] is True
    assert res.metadata["ocr"] is False


def test_pymupdf_route_enforces_server_page_limit(monkeypatch):
    pymupdf = pytest.importorskip("pymupdf")
    monkeypatch.setenv("MUSE_DOCUMENT_MAX_PAGES", "1")
    client, _ = _client_with_fake(pymupdf_rt.PyMuPDFParseModel())
    with pymupdf.open() as document:
        document.new_page()
        document.new_page()
        raw = document.tobytes()
    response = client.post("/v1/documents/parse", files={"file": ("paper.pdf", raw)})
    assert response.status_code == 400
    assert "2 pages, exceeding max_pages=1" in response.json()["error"]["message"]


def test_pymupdf_runtime_mocked_parse(monkeypatch):
    fake_page = MagicMock()
    fake_page.rect = SimpleNamespace(width=612.0, height=792.0)
    fake_page.find_tables.return_value = SimpleNamespace(tables=[])
    fake_page.get_text.return_value = {
        "blocks": [
            {
                "type": 0,
                "bbox": (72.0, 72.0, 300.0, 90.0),
                "lines": [{"spans": [{"text": "Main Heading", "size": 18.0, "flags": 16}]}],
            },
            {
                "type": 0,
                "bbox": (72.0, 110.0, 500.0, 130.0),
                "lines": [{"spans": [{"text": "Body paragraph text.", "size": 10.0, "flags": 0}]}],
            },
            {
                "type": 0,
                "bbox": (72.0, 140.0, 500.0, 160.0),
                "lines": [{"spans": [{"text": "Second body line.", "size": 10.0, "flags": 0}]}],
            },
        ]
    }
    fake_doc = MagicMock()
    fake_doc.is_pdf = True
    fake_doc.needs_pass = False
    fake_doc.page_count = 1
    fake_doc.metadata = {"title": "Test PDF", "author": "Tester"}
    fake_doc.__iter__.side_effect = lambda: iter([fake_page])

    fake_pymupdf = SimpleNamespace(open=lambda **kw: fake_doc)
    monkeypatch.setattr(pymupdf_rt, "pymupdf", fake_pymupdf)

    model = pymupdf_rt.PyMuPDFParseModel(model_id="pymupdf-parse")
    res = model.parse(minimal_probe_pdf(), filename="test.pdf")
    assert res.page_count == 1
    assert "# Main Heading" in res.markdown
    assert "Body paragraph text." in res.markdown
    assert res.metadata["title"] == "Test PDF"


def test_encode_parse_result_shape():
    res = DocumentParseResult(markdown="# Hi\n", page_count=1, model_id="m", elapsed_ms=12)
    encoded = encode_parse_result(res)
    assert encoded["id"].startswith("docparse-")
    assert encoded["object"] == "document.parse"
    assert encoded["page_count"] == 1
    assert "text" not in encoded
