"""The DISCOVERY seam: AST-read, validated per-modality agent descriptions."""
from __future__ import annotations

import logging

import pytest

from muse.core.discovery import modality_discovery
from muse.core.registry import ModalityRegistry

ROUTE = (
    '{"method": "POST", "path": "/v1/x", "request_content_type": "application/json",'
    ' "response_content_type": "application/json", "compat": None, "mcp_tool": "muse_x",'
    ' "file_fields": [], "media_fields": [], "example": {"model": "<model>"}}'
)


def _pkg(tmp_path, body):
    pkg = tmp_path / "audio_x"
    pkg.mkdir()
    (pkg / "__init__.py").write_text('MODALITY = "audio/x"\n' + body)
    return tmp_path


def test_modality_discovery_reads_literal(tmp_path):
    _pkg(tmp_path, f'DISCOVERY = {{"summary": "s", "use_for": ["a"], "not_for": [], "routes": [{ROUTE}]}}\n')
    assert modality_discovery([tmp_path])["audio/x"]["routes"][0]["mcp_tool"] == "muse_x"


def test_get_route_may_have_no_request_content_type(tmp_path):
    route = ROUTE.replace('"method": "POST"', '"method": "GET"').replace(
        '"request_content_type": "application/json"', '"request_content_type": None')
    _pkg(tmp_path, f'DISCOVERY = {{"summary": "s", "use_for": [], "not_for": [], "routes": [{route}]}}\n')
    assert "audio/x" in modality_discovery([tmp_path])


def test_route_can_declare_alternative_capabilities(tmp_path):
    route = ROUTE[:-1] + ', "requires_any": ["supports_x", "supports_y"]}'
    _pkg(tmp_path, f'DISCOVERY = {{"summary": "s", "use_for": [], "not_for": [], "routes": [{route}]}}\n')
    got = modality_discovery([tmp_path])["audio/x"]["routes"][0]
    assert got["requires_any"] == ["supports_x", "supports_y"]


@pytest.mark.parametrize("fields", [
    '"requires_any": []', '"requires_any": ["dtype"]', '"requires_any": "supports_x"',
    '"requires_any": ["supports_x"], "supported_by_default": 1', '"supported_by_default": True',
])
def test_malformed_route_capabilities_skipped(tmp_path, fields):
    route = ROUTE[:-1] + f', {fields}}}'
    _pkg(tmp_path, f'DISCOVERY = {{"summary": "s", "use_for": [], "not_for": [], "routes": [{route}]}}\n')
    assert "audio/x" not in modality_discovery([tmp_path])


def test_route_may_declare_text_media_fields(tmp_path):
    route = ROUTE[:-1] + ', "text_media_fields": {"svg": "image/svg+xml"}}'
    _pkg(tmp_path, f'DISCOVERY = {{"summary": "s", "use_for": [], "not_for": [], "routes": [{route}]}}\n')
    got = modality_discovery([tmp_path])["audio/x"]["routes"][0]
    assert got["text_media_fields"] == {"svg": "image/svg+xml"}


@pytest.mark.parametrize("bad", ['["svg"]', '{"svg": 1}', '{"svg": "svg"}', '{1: "image/svg+xml"}'])
def test_malformed_text_media_fields_skipped(tmp_path, bad):
    route = ROUTE[:-1] + f', "text_media_fields": {bad}}}'
    _pkg(tmp_path, f'DISCOVERY = {{"summary": "s", "use_for": [], "not_for": [], "routes": [{route}]}}\n')
    assert "audio/x" not in modality_discovery([tmp_path])


def test_route_may_declare_mcp_defaults(tmp_path):
    route = ROUTE[:-1] + ', "mcp_defaults": {"response_format": "zip", "n": 1}}'
    _pkg(tmp_path, f'DISCOVERY = {{"summary": "s", "use_for": [], "not_for": [], "routes": [{route}]}}\n')
    got = modality_discovery([tmp_path])["audio/x"]["routes"][0]
    assert got["mcp_defaults"] == {"response_format": "zip", "n": 1}


@pytest.mark.parametrize("bad", ['["zip"]', '{"f": [1]}', '{"f": None}', '{1: "zip"}', '{"": 1}'])
def test_malformed_mcp_defaults_skipped(tmp_path, bad):
    route = ROUTE[:-1] + f', "mcp_defaults": {bad}}}'
    _pkg(tmp_path, f'DISCOVERY = {{"summary": "s", "use_for": [], "not_for": [], "routes": [{route}]}}\n')
    assert "audio/x" not in modality_discovery([tmp_path])


@pytest.mark.parametrize("body", [
    'DISCOVERY = {"summary": "s", "use_for": [], "not_for": []}\n',
    f'DISCOVERY = {{"summary": 1, "use_for": [], "not_for": [], "routes": [{ROUTE}]}}\n',
    f'DISCOVERY = {{"summary": "s", "use_for": [], "not_for": [], "routes": [{ROUTE[:-1]}, "extra": 1}}]}}\n',
    f'DISCOVERY = {{"summary": "s", "use_for": [], "not_for": [], "routes": [{ROUTE.replace("POST", "PUT")}]}}\n',
    'DISCOVERY = {"summary": "s", "use_for": [], "not_for": [], "routes": []}\n',
    'DISCOVERY = "nope"\n',
])
def test_malformed_discovery_is_skipped(tmp_path, caplog, body):
    _pkg(tmp_path, body)
    with caplog.at_level(logging.WARNING):
        assert "audio/x" not in modality_discovery([tmp_path])
    assert "DISCOVERY" in caplog.text
    assert "audio/x" in caplog.text


def test_pipeline_modalities_declare_discovery():
    d = modality_discovery()
    for tag, tool in [("audio/speech", "muse_speak"), ("audio/alignment", "muse_align"),
                      ("audio/transcription", "muse_transcribe"),
                      ("audio/transcription", "muse_translate_audio"),
                      ("audio/quality", "muse_assess_audio_quality")]:
        assert tool in {r["mcp_tool"] for r in d[tag]["routes"]}


def test_routes_report_whether_model_is_optional(tmp_path):
    """A route listed in the package's MODEL_OPTIONAL_PATHS says so, so the
    capabilities document, llms.txt and MCP schemas can drop `model`."""
    other = ROUTE.replace('"/v1/x"', '"/v1/y"').replace("muse_x", "muse_y")
    _pkg(tmp_path, 'MODEL_OPTIONAL_PATHS = ("/v1/x",)\n'
         f'DISCOVERY = {{"summary": "s", "use_for": [], "not_for": [], '
         f'"routes": [{ROUTE}, {other}]}}\n')
    routes = modality_discovery([tmp_path])["audio/x"]["routes"]
    assert [r["model_optional"] for r in routes] == [True, False]


def test_default_scan_returns_copies_of_the_cached_declarations():
    """dirs=None reads the memoized declarations: annotating or mutating the
    result must never reach the cache."""
    from muse.core import discovery

    first = modality_discovery()
    route = first["image/pixelart"]["routes"][0]
    assert route["model_optional"] is True
    route["path"] = "/mutated"
    first["image/pixelart"]["routes"].clear()
    again = modality_discovery()
    assert again["image/pixelart"]["routes"][0]["path"] == "/v1/images/pixelize"
    cached = dict(discovery._declarations("DISCOVERY", None))["image/pixelart"]
    assert all("model_optional" not in r for r in cached["routes"])


def test_bundled_model_optional_routes_are_marked():
    d = modality_discovery()
    flags = {r["path"]: r["model_optional"] for m in d.values() for r in m["routes"]}
    assert flags["/v1/images/pixelize"] and flags["/v1/images/autotile"]
    assert flags["/v1/translate"] and flags["/languages"]
    assert not flags["/v1/images/generations"] and not flags["/v1/systemone"]
