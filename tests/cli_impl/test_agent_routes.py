"""Discovery entry points: /, /.well-known/muse.json, /llms.txt, full OpenAPI."""
from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel

from muse.cli_impl import agent_routes
from muse.core.discovery import modality_discovery

from tests.cli_impl.test_gateway_capabilities import (  # noqa: F401
    _catalog, director_spy, gateway_client, manifest_calls, revalidate_calls, state,
)


def test_openapi_lists_every_declared_route(gateway_client):
    from muse import __version__

    doc = gateway_client.get("/openapi.json").json()
    assert doc["info"]["version"] == __version__
    paths = doc["paths"]
    for d in modality_discovery().values():
        for r in d["routes"]:
            assert r["method"].lower() in paths[r["path"]]
    assert "/{full_path}" not in paths


def test_readme_indexes_gateway_operations(gateway_client):
    readme = (Path(__file__).resolve().parents[2] / "README.md").read_text(encoding="utf-8")
    index = readme.split("## HTTP endpoints", 1)[1].split("## MCP server", 1)[0]
    table = "\n".join(line for line in index.splitlines() if line.startswith("|"))
    documented = set(re.findall(r"`([A-Z]+) (/[^\s`]*)`", table))
    paths = gateway_client.get("/openapi.json").json()["paths"]
    operations = {
        (method.upper(), path)
        for path, item in paths.items()
        for method in item if method in {"get", "post", "put", "delete", "patch"}
    }
    # FastAPI serves its schema and reference pages outside OpenAPI.
    assert documented == operations | {("GET", p) for p in ("/openapi.json", "/docs", "/redoc")}


def test_openapi_describes_the_discovery_entry_points(gateway_client):
    paths = gateway_client.get("/openapi.json").json()["paths"]
    assert "/.well-known/muse.json" in paths
    root = paths["/"]["get"]["responses"]
    assert {"application/json", "text/markdown", "text/plain"} <= set(root["200"]["content"])
    assert "307" in root
    for path in ("/llms.txt", "/llms-full.txt", "/v1/capabilities"):
        op = paths[path]["get"]
        expected = {"modality", "model", "q", "loaded"}
        if path == "/llms.txt":
            expected.add("full")
        assert {p["name"] for p in op["parameters"] if p["in"] == "query"} == expected
        assert "404" in op["responses"]
        media = gateway_client.get(path).headers["content-type"].split(";")[0]
        assert set(op["responses"]["200"]["content"]) == {media}


def test_openapi_separates_inference_and_admin_credentials(gateway_client, monkeypatch):
    monkeypatch.setenv("MUSE_INFERENCE_TOKEN", "private-inference-secret")
    monkeypatch.setenv("MUSE_ADMIN_TOKEN", "private-admin-secret")
    response = gateway_client.get("/openapi.json")
    assert "private-inference-secret" not in response.text
    assert "private-admin-secret" not in response.text
    api = response.json()
    schemes = api["components"]["securitySchemes"]
    for name in ("MuseInference", "MuseAdmin"):
        assert schemes[name]["type"] == "http" and schemes[name]["scheme"] == "bearer"
    paths = api["paths"]
    assert not any(path.endswith(("/pin", "/unpin")) for path in paths)
    assert "/v1/telemetry/summary" not in paths
    for path in ("/llms.txt", "/v1/capabilities", "/v1/models", "/v1/audio/speech/voices"):
        assert not paths[path]["get"].get("security")
    for path in ("/v1/audio/speech", "/v1/audio/speech/voices", "/completion"):
        assert paths[path]["post"]["security"] == [{"MuseInference": []}, {}]
    for path in ("/v1/admin/jobs", "/status", "/snapshot.sqlite"):
        op = paths[path]["get"]
        assert op["security"] == [{"MuseAdmin": []}, {}]
        assert all(p["name"].lower() != "authorization" for p in op.get("parameters", []))
    assert "/v1/admin/memory" not in paths
    assert "/v1/admin/workers" not in paths
    assert "/v1/admin/models/{model_id}/status" not in paths


def test_openapi_uses_gateway_model_rules_and_examples(gateway_client):
    doc = gateway_client.get("/openapi.json").json()
    for d in modality_discovery().values():
        for r in d["routes"]:
            path = r["path"]
            op = doc["paths"][path][r["method"].lower()]
            params = {p["name"]: p for p in op.get("parameters", [])}
            for name, p in params.items():
                if name in r["example"]:
                    assert p["example"] == r["example"][name], path
            if r["request_content_type"] is None:
                required = params["model"]["required"]
            else:
                content = op["requestBody"]["content"][r["request_content_type"]]
                assert content["example"] == {
                    name: v for name, v in r["example"].items() if name not in params
                }, path
                schema = content["schema"]
                if "$ref" in schema:
                    schema = _pointer(doc, schema["$ref"])
                required = "model" in schema.get("required", [])
                if required:
                    assert schema["properties"]["model"]["type"] == "string", path
            assert required == (not r["model_optional"]), path


def test_openapi_describes_model_requirements(gateway_client):
    paths = gateway_client.get("/openapi.json").json()["paths"]
    edits = paths["/v1/images/edits"]["post"]["description"]
    assert "supports_inpainting" in edits and "supports_reference_images" in edits
    assert "supports_saved_voices" in paths["/v1/audio/speech/voices"]["post"]["description"]


def test_openapi_includes_parsed_bodies_without_changing_handlers(gateway_client):
    paths = gateway_client.get("/openapi.json").json()["paths"]
    for path in ("/v1/translate", "/translate"):
        media = paths[path]["post"]["requestBody"]["content"]
        for name in ("application/json", "application/x-www-form-urlencoded", "multipart/form-data"):
            assert set(media[name]["schema"]["required"]) == {"q", "source", "target"}
    for path in ("/v1/systemone", "/v1/systemone/batch"):
        body = paths[path]["post"]["requestBody"]["content"]["application/json"]["schema"]
        assert "model" in body["required"]
        if path.endswith("/batch"):
            items = body["properties"]["items"]
            assert items["maxItems"] == 64
            body = items["items"]
        assert {"state", "questions"} <= set(body["required"])
        assert body["properties"]["questions"]["maxProperties"] == 16


def test_openapi_declares_the_default_response_and_audio_variants(gateway_client):
    paths = gateway_client.get("/openapi.json").json()["paths"]
    for d in modality_discovery().values():
        for route in d["routes"]:
            op = paths[route["path"]][route["method"].lower()]
            assert route["response_content_type"] in op["responses"]["200"]["content"], route["path"]
    speech = paths["/v1/audio/speech"]["post"]["responses"]["200"]["content"]
    assert {"audio/wav", "audio/ogg", "text/event-stream", "application/json"} <= set(speech)
    for path in ("/v1/audio/music", "/v1/audio/sfx"):
        audio = paths[path]["post"]["responses"]["200"]["content"]
        assert set(audio) == {"audio/wav", "audio/ogg", "audio/mpeg", "audio/flac"}


def test_openapi_includes_non_json_outputs(gateway_client):
    paths = gateway_client.get("/openapi.json").json()["paths"]
    formats = {
        "/v1/music/midi": {"audio/midi"},
        "/v1/audio/process": {"audio/wav", "audio/flac", "audio/ogg"},
        "/v1/audio/separate": {"audio/wav", "audio/flac"},
        "/v1/images/autotile": {"application/zip"},
        "/v1/images/spritesheet": {"application/zip", "image/png"},
        "/v1/images/vectorize": {"image/svg+xml"},
    }
    for name in ("pixelize", "inpaint", "matting"):
        formats[f"/v1/images/{name}"] = {"image/png"}
    for name in ("transcriptions", "translations"):
        formats[f"/v1/audio/{name}"] = {"text/plain", "text/vtt", "application/x-subrip"}
    for path in ("/v1/chat/completions", "/v1/completions", "/completion"):
        formats[path] = {"text/event-stream"}
    for path, alternatives in formats.items():
        content = paths[path]["post"]["responses"]["200"]["content"]
        assert set(content) == alternatives | {"application/json"}, path
        assert all(content[mime]["schema"]["type"] == "string" for mime in alternatives)


def test_speech_request_schema_present(gateway_client):
    op = gateway_client.get("/openapi.json").json()["paths"]["/v1/audio/speech"]["post"]
    assert "requestBody" in op
    assert op["description"] == modality_discovery()["audio/speech"]["summary"]


def _refs(node):
    if isinstance(node, dict):
        if isinstance(node.get("$ref"), str):
            yield node["$ref"]
        for v in node.values():
            yield from _refs(v)
    elif isinstance(node, list):
        for v in node:
            yield from _refs(v)


def _pointer(doc, ref):
    assert ref.startswith("#/"), ref
    node = doc
    for part in ref[2:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        assert isinstance(node, dict) and part in node, f"unresolved $ref {ref}"
        node = node[part]
    return node


def test_every_ref_in_merged_openapi_resolves(gateway_client):
    doc = gateway_client.get("/openapi.json").json()
    refs = set(_refs(doc))
    assert len(refs) > 20  # the modality request schemas are actually merged in
    for ref in sorted(refs):
        assert isinstance(_pointer(doc, ref), dict), ref


def test_openapi_is_cached(gateway_client):
    gateway_client.get("/openapi.json")
    app = gateway_client.app
    first = app.openapi_schema
    assert first is not None and app.openapi() is first


def test_root_and_well_known_point_at_capabilities(gateway_client):
    well_known = gateway_client.get("/.well-known/muse.json").json()
    assert well_known.items() >= agent_routes.POINTER.items()
    assert well_known["capabilities"] == "/v1/capabilities"

    root = gateway_client.get("/").json()
    for k, v in well_known.items():
        assert root[k] == v
    assert root["dashboard"] == "/dashboard"
    assert root["llms_full_txt"] == "/llms-full.txt"
    assert "modalities" in root
    assert "summary" in root
    assert "auth" in root


def test_root_content_negotiation(gateway_client):
    html_resp = gateway_client.get(
        "/", headers={"Accept": "text/html,application/xhtml+xml,*/*;q=0.8"},
        follow_redirects=False,
    )
    assert html_resp.status_code == 307
    assert html_resp.headers["location"] == "/dashboard"

    md_resp = gateway_client.get("/", headers={"Accept": "text/markdown"})
    assert md_resp.status_code == 200
    assert md_resp.headers["content-type"].startswith("text/markdown")
    assert md_resp.text.startswith("# muse")


def test_llms_txt_and_full_are_markdown(gateway_client):
    r = gateway_client.get("/llms.txt")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/markdown")
    assert r.text.startswith("#")

    r_full = gateway_client.get("/llms-full.txt")
    assert r_full.status_code == 200
    assert r_full.headers["content-type"].startswith("text/markdown")
    assert len(r_full.text) >= len(r.text)


def test_discovery_reports_actual_access_for_this_request(gateway_client, monkeypatch):
    monkeypatch.setenv("MUSE_INFERENCE_TOKEN", "inference-example-value")
    monkeypatch.setenv("MUSE_ADMIN_TOKEN", "admin-example-value")
    monkeypatch.setenv("MUSE_ADMIN_TRUSTED_CIDRS", "127.0.0.0/8")
    client = TestClient(gateway_client.app, client=("127.0.0.1", 1234))
    for headers, mode in [({}, "none"), ({"Forwarded": "for=192.0.2.1"}, "bearer")]:
        root = client.get("/", headers=headers)
        caps = client.get("/v1/capabilities", headers=headers)
        access = root.json()["auth"]
        assert caps.json()["server"]["auth"] == access
        assert access["inference"] == access["admin"] == access["telemetry"] == mode
        for path in ("/llms.txt", "/llms-full.txt"):
            guide = client.get(path, headers=headers)
            assert ("MUSE_INFERENCE_TOKEN" in guide.text) == (mode == "bearer")
            assert ("MCP client does not send" in guide.text) == (mode == "bearer")
            for r in (root, caps, guide):
                assert "example-value" not in r.text
                assert "127.0.0.0/8" not in r.text
                assert "no-store" in r.headers["cache-control"]


def test_root_uses_capabilities_memory_sample(gateway_client, monkeypatch, director_spy):
    from muse.core import memory_probe

    samples = []
    monkeypatch.setenv("MUSE_GPU_HEADROOM_GB", "0")
    monkeypatch.setenv("MUSE_CPU_HEADROOM_GB", "2")
    monkeypatch.setattr(memory_probe, "gpu_total_gb", lambda: 12)
    monkeypatch.setattr(memory_probe, "gpu_free_gb", lambda: samples.append(1) or 7)
    monkeypatch.setattr(memory_probe, "cpu_free_gb", lambda: 8)
    director_spy.eviction_policy = "fewest"
    root = gateway_client.get("/").json()
    assert root["hardware"]["vram_usable_gb"] == 7
    assert root["hardware"]["ram_usable_gb"] == 6
    assert root["summary"]["eviction_policy"] == "fewest"
    assert len(samples) == 1
    caps = gateway_client.get("/v1/capabilities").json()
    for field, value in root["hardware"].items():
        assert caps["server"]["logistics"][field] == value


def test_discovery_without_dashboard(state, manifest_calls, revalidate_calls, monkeypatch):
    from muse.cli_impl.gateway import build_gateway

    monkeypatch.setenv("MUSE_TELEMETRY_ENABLED", "false")
    client = TestClient(build_gateway(state=state))
    browser = client.get("/", headers={"Accept": "text/html"})
    assert browser.status_code == 200
    root = client.get("/").json()
    assert not root.get("dashboard")
    assert "telemetry_logs" not in root
    assert "/v1/telemetry/" not in client.get("/llms.txt").text
    assert root["auth"]["telemetry"] == "disabled"
    wk = client.get("/.well-known/muse.json").json()
    assert wk == {**agent_routes.POINTER, "auth": root["auth"]}
    for path in ("/llms.txt", "/llms-full.txt", "/.well-known/muse.json", "/v1/capabilities"):
        assert "/dashboard" not in client.get(path).text


def test_markdown_and_root_links_under_mount(gateway_client):
    client = TestClient(gateway_client.app, root_path="/tools/muse")
    root = client.get("/", headers={"Accept": "*/*"})
    assert "accept" in root.headers["vary"].lower()
    well_known = client.get("/.well-known/muse.json").json()
    links = client.get("/v1/capabilities").json()["server"]["links"]
    for name in links:
        assert links[name] == root.json()[name] == well_known[name]
        assert links[name].startswith("/tools/muse/")
    guide = client.get("/llms.txt").text
    assert links["status"] == "/tools/muse/status"
    assert links["snapshot"] == "/tools/muse/snapshot.sqlite"
    assert links["snapshot"] in guide
    assert links["status"] in guide
    for name in ("report", "traces", "series", "profiles"):
        path = "/tools/muse/v1/telemetry/" + name
        assert links["telemetry_" + name] == path
        assert path in guide
    assert links["telemetry_logs"] == "/tools/muse/v1/telemetry/logs/{model}"
    assert links["telemetry_logs"] in guide
    assert "errors_only=true" in guide
    md = client.get("/", headers={"Accept": "text/plain"})
    assert md.headers["content-type"].startswith("text/plain")
    assert "](/tools/muse/llms.txt?modality=audio/speech)" in md.text
    assert "MUSE_SERVER=http://testserver/tools/muse" in md.text
    html = client.get("/", headers={"Accept": "text/html"}, follow_redirects=False)
    assert html.headers["location"] == "/tools/muse/dashboard"
    assert "accept" in html.headers["vary"].lower()


def test_mounted_gateway_discovery_and_default_model_routing(gateway_client, monkeypatch):
    parent = FastAPI()
    parent.mount("/tools/muse", gateway_client.app)
    client = TestClient(parent)
    links = client.get("/tools/muse/.well-known/muse.json").json()
    server = client.get(links["capabilities"]).json()["server"]
    assert server["mcp"]["env"]["MUSE_SERVER"] == "http://testserver/tools/muse"
    assert "MUSE_SERVER=http://testserver/tools/muse" in client.get(links["llms_txt"]).text
    monkeypatch.setattr("muse.cli_impl.gateway._resolve_default_model", lambda tag: None)
    response = client.post("/tools/muse/translate", json={"q": "hello", "target": "es"})
    assert response.json()["error"]["code"] == "no_default_model"


@pytest.mark.parametrize("path", ["/llms.txt", "/llms-full.txt"])
def test_markdown_filters_and_examples(path, gateway_client, director_spy):
    for params in ({"modality": "audio/speech"}, {"model": "fake-tts"}):
        r = gateway_client.get(path, params=params)
        assert r.status_code == 200
        assert "fake-tts" in r.text and "fake-asr" not in r.text
        assert "POST /v1/audio/transcriptions" not in r.text
        assert "GET /v1/audio/speech/voices" in r.text
        assert "query" in r.text and "light" in r.text
        # Narrow filters auto-expand full examples inline on /llms.txt too.
        assert "Hello from muse." in r.text
        query = "?model=fake-tts" if "model" in params else "?modality=audio/speech"
        assert "](/llms.txt)" in r.text
        assert f"](/v1/capabilities{query})" in r.text
        assert "audio/wav" in r.text and "muse_speak" in r.text
        assert "model" in r.text and "voice" in r.text
        if "model" in params:
            assert '"model": "fake-tts"' in r.text
            assert '"model": "<model>"' not in r.text
    for params in ({"modality": "nope"}, {"model": "unknown"},
                   {"modality": "audio/speech", "model": "fake-asr"}):
        resp = gateway_client.get(path, params=params)
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "not_found"
    assert director_spy.acquire_calls == 0


def test_llms_txt_and_capabilities_support_search_and_loaded_filter(gateway_client, director_spy):
    # Keyword search finds matching modalities/models and auto-expands examples.
    r = gateway_client.get("/llms.txt", params={"q": "text-to-speech"})
    assert r.status_code == 200
    assert "fake-tts" in r.text and "fake-asr" not in r.text
    assert "Hello from muse." in r.text

    # Broad keyword matches both speech synthesis and speech recognition.
    broad = gateway_client.get("/llms.txt", params={"q": "speech"})
    assert broad.status_code == 200
    assert "fake-tts" in broad.text and "fake-asr" in broad.text

    caps_q = gateway_client.get("/v1/capabilities", params={"q": "fake-asr"}).json()
    assert [m["id"] for m in caps_q["models"]] == ["fake-asr"]
    assert [m["modality"] for m in caps_q["modalities"]] == ["audio/transcription"]

    # Residency filter (?loaded=true) returns only currently loaded models.
    caps_none = gateway_client.get("/v1/capabilities", params={"loaded": "true"}).json()
    assert caps_none["models"] == []

    director_spy.loaded["fake-tts"] = SimpleNamespace(pool="cpu", memory_gb=0.5, last_touched_at=0.0)
    caps_warm = gateway_client.get("/v1/capabilities", params={"loaded": "true"}).json()
    assert [m["id"] for m in caps_warm["models"]] == ["fake-tts"]
    guide_warm = gateway_client.get("/llms.txt", params={"loaded": "true"}).text
    assert "fake-tts" in guide_warm and "fake-asr" not in guide_warm


def test_filter_on_supported_but_inactive_modality(gateway_client, director_spy):
    params = {"modality": "music/midi"}
    assert gateway_client.get("/v1/capabilities", params=params).json()["models"] == []
    for path in ("/llms.txt", "/llms-full.txt"):
        response = gateway_client.get(path, params=params)
        assert response.status_code == 200
        assert "No model is enabled" in response.text
        assert "POST /v1/music/midi" in response.text
        assert "muse_generate_midi" in response.text
        assert "fake-tts" not in response.text
    assert director_spy.acquire_calls == 0


def test_unknown_model_skips_live_state_and_option_hooks(gateway_client, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("an unknown model does not need live state or catalog options")

    monkeypatch.setattr("muse.cli_impl.gateway._build_server_logistics", unexpected)
    monkeypatch.setattr("muse.cli_impl.gateway._model_options", unexpected)
    for path in ("/llms.txt", "/llms-full.txt", "/v1/capabilities"):
        assert gateway_client.get(path, params={"model": "missing"}).status_code == 404


def test_guides_skip_unused_voice_catalog_and_model_checks(
    gateway_client, monkeypatch, manifest_calls, revalidate_calls,
):
    calls = []
    monkeypatch.setattr("muse.cli_impl.gateway._model_options",
                        lambda facts: calls.extend(f.id for f in facts) or {})
    gateway_client.get("/llms.txt?model=fake-tts").raise_for_status()
    assert manifest_calls == revalidate_calls == ["fake-tts"]
    for path in ("/", "/llms-full.txt", "/llms.txt"):
        gateway_client.get(path).raise_for_status()
    assert calls == []
    revalidate_calls.clear()
    gateway_client.get("/v1/capabilities?modality=audio/speech").raise_for_status()
    assert calls == revalidate_calls == ["fake-tts"]


def test_loading_and_queue_state_match_across_discovery(gateway_client, director_spy, state):
    state.concurrency_gate = SimpleNamespace(depths=lambda: {"fake-tts": 2})
    director_spy.in_flight_loads = {"fake-tts": object()}
    assert gateway_client.get("/").json()["summary"]["in_flight_loads"] == ["fake-tts"]
    text = gateway_client.get("/llms.txt?modality=audio/speech").text
    line = next(line for line in text.splitlines() if "model fake-tts (" in line)
    assert "loading" in line and "queue=2" in line and "cold" not in line
    assert "0 ms" not in text


def test_broken_router_is_skipped(monkeypatch, gateway_client):
    real = agent_routes.discover_modalities

    def broken(dirs):
        out = dict(real(dirs))

        def boom(_registry):
            raise RuntimeError("nope")

        out["audio/speech"] = boom
        return out

    monkeypatch.setattr(agent_routes, "discover_modalities", broken)
    gateway_client.app.openapi_schema = None
    paths = gateway_client.get("/openapi.json").json()["paths"]
    assert "/v1/audio/speech" not in paths
    assert "/v1/embeddings" in paths


def test_component_name_collision_is_renamed(monkeypatch):
    from pydantic import create_model

    def make(field_type):
        Req = create_model("Req", x=(field_type, ...))

        def build(_registry):
            r = APIRouter()

            def f(body: Req):
                return {}

            f.__annotations__["body"] = Req
            r.add_api_route("/v1/zz/" + field_type.__name__, f, methods=["POST"])
            return r
        return build

    monkeypatch.setattr(
        agent_routes, "discover_modalities",
        lambda dirs: {"zz/one": make(int), "zz/two": make(str)},
    )
    from fastapi import FastAPI

    merged = agent_routes.merge_openapi(FastAPI().openapi())
    schemas = merged["components"]["schemas"]
    assert "Req" in schemas and "ZzTwoReq" in schemas
    assert schemas["Req"] != schemas["ZzTwoReq"]
    ref = merged["paths"]["/v1/zz/str"]["post"]["requestBody"]["content"][
        "application/json"]["schema"]["$ref"]
    assert ref.endswith("/ZzTwoReq")


def test_index_links_to_scoped_examples_under_mount(gateway_client):
    parent = FastAPI()
    parent.mount("/tools/muse", gateway_client.app)
    client = TestClient(parent)
    index = client.get("/tools/muse/llms.txt").text
    path = "/tools/muse/llms.txt?modality=audio/speech"
    assert f"[audio/speech]({path})" in index
    assert "POST /v1/audio/speech" not in index
    guide = client.get(path)
    assert guide.status_code == 200
    assert "Hello from muse." in guide.text and "fake-asr" not in guide.text
