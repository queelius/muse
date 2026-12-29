"""The capabilities document: pure build + worker route."""
from __future__ import annotations

import json

import pytest
from fastapi import APIRouter
from fastapi.testclient import TestClient

from muse.core.capabilities import (
    ModelFacts,
    ModelState,
    UnknownFilter,
    build_document,
    filter_document,
    model_facts,
    render_llms_txt,
    server_block,
)
from muse.core.model_notes import ModelNotes
from muse.core.provenance import ArtifactComponent, ModelRevision

REV = "a" * 40
BASE_REV = "b" * 40

DISCOVERY = {
    "audio/speech": {
        "summary": "Text-to-speech.",
        "use_for": ["narration"],
        "not_for": ["music"],
        "routes": [{
            "method": "POST", "path": "/v1/audio/speech",
            "request_content_type": "application/json",
            "response_content_type": "audio/wav", "compat": "openai:audio.speech",
            "mcp_tool": "muse_speak", "file_fields": [], "media_fields": [],
            "example": {"model": "<model>", "input": "hi"},
        }],
    },
    "audio/transcription": {
        "summary": "Speech-to-text.",
        "use_for": ["transcripts"],
        "not_for": ["alignment"],
        "routes": [{
            "method": "POST", "path": "/v1/audio/transcriptions",
            "request_content_type": "multipart/form-data",
            "response_content_type": "application/json", "compat": None,
            "mcp_tool": "muse_transcribe", "file_fields": ["file"], "media_fields": [],
            "example": {"model": "<model>"},
        }],
    },
}


def _facts(model_id="kokoro-82m", modality="audio/speech", caps=None, components=None,
           digest=None, memory_gb=0.5) -> ModelFacts:
    rev = ModelRevision(
        model_id, REV,
        components if components is not None
        else (ArtifactComponent("weights", "hexgrad/Kokoro-82M", REV),),
        digest,
    )
    return ModelFacts(
        id=model_id, modality=modality, hf_repo="hexgrad/Kokoro-82M", license="Apache 2.0",
        revision=rev,
        notes=ModelNotes("Fast TTS.", ("fast",), ("English-centric",), "good"),
        capabilities=caps if caps is not None else {"voices": ["af_heart"], "sample_rate": 24000},
        memory_gb=memory_gb,
    )


def _state(**kw) -> ModelState:
    base = dict(loaded=False, last_cold_load_seconds=4.5, queue_depth=0,
                unservable_reason=None)
    base.update(kw)
    return ModelState(**base)


SERVER = server_block(version="1.2.3", node="box", base_url="http://box:8000")


def _doc(models, **kw):
    return build_document(server=SERVER, discovery=DISCOVERY, models=models, **kw)


def test_document_shape_and_filters():
    whisper = _facts("whisper-base", "audio/transcription", caps={"supports_translation": True})
    doc = _doc([(whisper, _state(loaded=True)), (_facts(), _state())])

    assert list(doc) == ["object", "server", "modalities", "models"]
    assert doc["object"] == "muse.capabilities"
    assert doc["server"] == {
        "version": "1.2.3",
        "node": "box",
        "links": {
            "openapi": "/openapi.json", "models": "/v1/models",
            "capabilities": "/v1/capabilities", "llms_txt": "/llms.txt",
        },
        "mcp": {
            "install": 'uvx --from "museq[mcp]>=1.2" muse mcp',
            "env": {"MUSE_SERVER": "http://box:8000"},
        },
    }
    speech = next(m for m in doc["modalities"] if m["modality"] == "audio/speech")
    assert set(speech) == {"modality", "summary", "use_for", "not_for", "routes", "models"}
    assert speech["models"] == ["kokoro-82m"]
    assert speech["routes"] == DISCOVERY["audio/speech"]["routes"]

    # Models sorted by id; every key present.
    assert [m["id"] for m in doc["models"]] == ["kokoro-82m", "whisper-base"]
    kokoro = doc["models"][0]
    assert list(kokoro) == [
        "id", "modality", "hf_repo", "license", "revision", "components",
        "summary", "strengths", "limits", "quality_tier", "capabilities",
        "loaded", "memory_gb", "last_cold_load_seconds", "queue_depth",
        "unservable_reason", "options",
    ]
    assert kokoro["options"] == {}
    assert kokoro["revision"] == REV
    assert kokoro["components"] == [
        {"role": "weights", "repo": "hexgrad/Kokoro-82M", "revision": REV},
    ]
    assert kokoro["strengths"] == ["fast"] and kokoro["limits"] == ["English-centric"]
    assert kokoro["quality_tier"] == "good"
    assert kokoro["loaded"] is False and kokoro["last_cold_load_seconds"] == 4.5
    assert kokoro["queue_depth"] == 0 and kokoro["memory_gb"] == 0.5
    json.dumps(doc)  # serializable

    only_speech = _doc([(whisper, _state()), (_facts(), _state())], modality="audio/speech")
    assert [m["modality"] for m in only_speech["modalities"]] == ["audio/speech"]
    assert [m["id"] for m in only_speech["models"]] == ["kokoro-82m"]

    only_whisper = _doc([(whisper, _state()), (_facts(), _state())], model="whisper-base")
    assert [m["id"] for m in only_whisper["models"]] == ["whisper-base"]
    assert [m["modality"] for m in only_whisper["modalities"]] == ["audio/transcription"]
    assert only_whisper["modalities"][0]["models"] == ["whisper-base"]


def test_unknown_filters_raise():
    with pytest.raises(UnknownFilter):
        _doc([(_facts(), _state())], modality="video/nope")
    with pytest.raises(UnknownFilter):
        _doc([(_facts(), _state())], model="nope")
    # A model that exists but not in the requested modality.
    with pytest.raises(UnknownFilter):
        _doc([(_facts(), _state())], modality="audio/transcription", model="kokoro-82m")


def test_filter_document_is_pure_and_matches_build_filters():
    whisper = _facts("whisper-base", "audio/transcription")
    models = [(whisper, _state()), (_facts(), _state())]
    full = _doc(models)
    full["extra"] = ["kept"]
    before = json.dumps(full, sort_keys=True)

    by_mod = filter_document(full, modality="audio/speech")
    assert [m["id"] for m in by_mod["models"]] == ["kokoro-82m"]
    assert [m["modality"] for m in by_mod["modalities"]] == ["audio/speech"]
    assert by_mod["extra"] == ["kept"] and by_mod["server"] == full["server"]

    by_model = filter_document(full, model="whisper-base")
    assert by_model["modalities"] == _doc(models, model="whisper-base")["modalities"]
    assert [m["id"] for m in by_model["models"]] == ["whisper-base"]

    assert filter_document(full) == full
    assert json.dumps(full, sort_keys=True) == before  # input not mutated
    with pytest.raises(UnknownFilter):
        filter_document(full, modality="video/nope")
    with pytest.raises(UnknownFilter):
        filter_document(full, model="nope")
    with pytest.raises(UnknownFilter):
        filter_document(full, modality="audio/speech", model="whisper-base")


def test_modality_without_models_is_listed_with_empty_ids():
    doc = _doc([(_facts(), _state())])
    tr = next(m for m in doc["modalities"] if m["modality"] == "audio/transcription")
    assert tr["models"] == []
    # And it is a valid filter target.
    assert _doc([], modality="audio/transcription")["models"] == []


def test_model_filter_skips_copying_unrelated_routes_and_voices():
    class Unused:
        def __deepcopy__(self, memo):
            pytest.fail("unrelated discovery data should not be copied")

    models = [(_facts("speech"), None), (_facts("asr", "audio/transcription"), None)]
    discovery = {**DISCOVERY, "audio/transcription": {"routes": [Unused()]}}
    options = {"asr": {"voices": {"items": [Unused()]}}}
    doc = build_document(server=SERVER, discovery=discovery, models=models,
                         model="speech", options=options)
    assert [m["id"] for m in doc["models"]] == ["speech"]
    assert [m["modality"] for m in doc["modalities"]] == ["audio/speech"]


def test_model_of_undiscovered_modality_still_listed():
    doc = _doc([(_facts("x", "text/custom"), _state())])
    custom = next(m for m in doc["modalities"] if m["modality"] == "text/custom")
    assert custom == {
        "modality": "text/custom", "summary": None, "use_for": [], "not_for": [],
        "routes": [], "models": ["x"],
    }


def test_hidden_keys_never_appear():
    doc = _doc([(_facts(caps={"gguf_file": "x", "supports_tools": True}), _state())])
    assert doc["models"][0]["capabilities"] == {"supports_tools": True}


def test_state_none_means_loaded_and_unknown_cost():
    m = _doc([(_facts(), None)])["models"][0]
    assert m["loaded"] is True
    assert m["last_cold_load_seconds"] is None
    assert m["queue_depth"] is None
    assert m["unservable_reason"] is None


def test_multi_component_model_lists_every_component():
    comps = (
        ArtifactComponent("weights", "nerijs/pixel-art-xl", REV),
        ArtifactComponent("base", "stabilityai/sdxl-turbo", BASE_REV),
    )
    m = _doc([(_facts(components=comps, digest="d" * 16), _state())])["models"][0]
    assert m["components"] == [
        {"role": "weights", "repo": "nerijs/pixel-art-xl", "revision": REV},
        {"role": "base", "repo": "stabilityai/sdxl-turbo", "revision": BASE_REV},
    ]


def test_build_document_does_not_mutate_inputs():
    caps = {"supports_tools": True, "gguf_file": "x"}
    discovery = json.loads(json.dumps(DISCOVERY))
    doc = build_document(server=SERVER, discovery=discovery,
                         models=[(_facts(caps=caps), _state())])
    doc["modalities"][0]["routes"].append("junk")
    doc["models"][0]["capabilities"]["junk"] = 1
    assert discovery == DISCOVERY
    assert caps == {"supports_tools": True, "gguf_file": "x"}


def test_model_facts_from_manifest():
    manifest = {
        "model_id": "kokoro-82m", "modality": "audio/speech",
        "hf_repo": "hexgrad/Kokoro-82M", "license": "Apache 2.0",
        "summary": "Fast TTS.", "strengths": ["fast"], "limits": [],
        "quality_tier": "good",
        "capabilities": {"memory_gb": 0.5, "voices": ["af_heart"]},
    }
    rev = ModelRevision("kokoro-82m", REV, (), None)
    f = model_facts("kokoro-82m", manifest, revision=rev, memory_gb=0.75)
    assert f.modality == "audio/speech" and f.hf_repo == "hexgrad/Kokoro-82M"
    assert f.license == "Apache 2.0" and f.notes.quality_tier == "good"
    assert f.capabilities == {"memory_gb": 0.5, "voices": ["af_heart"]}
    assert f.memory_gb == 0.75 and f.revision is rev


def test_model_facts_tolerates_bad_types():
    f = model_facts("m", {"hf_repo": 3, "license": ["x"], "capabilities": "junk"},
                    revision=ModelRevision("m", None, (), None), memory_gb=None,
                    modality="audio/speech")
    assert f.hf_repo is None and f.license is None and f.capabilities == {}
    assert f.modality == "audio/speech"


def test_llms_txt_lists_modalities_and_links():
    text = render_llms_txt(_doc([(_facts(), _state())]))
    assert text.startswith("# muse")
    assert "/v1/capabilities" in text and "/openapi.json" in text
    assert "/llms.txt" not in text.split("\n", 1)[0]
    assert "audio/speech" in text and "Text-to-speech." in text
    assert "POST /v1/audio/speech" not in text
    assert "audio/transcription" in text
    assert "kokoro-82m" in text
    assert 'MUSE_SERVER=http://box:8000' in text
    assert "museq[mcp]" in text


def _sections(text):
    out, name = {}, None
    for line in text.splitlines():
        if line.startswith("## "):
            name = line[3:]
            out[name] = []
        elif name:
            out[name].append(line)
    return {k: "\n".join(v) for k, v in out.items()}


def test_llms_txt_follows_llmstxt_shape():
    """H1, one blockquote summary, H2 link lists, an Optional section."""
    text = render_llms_txt(_doc([(_facts(), _state())]))
    lines = text.splitlines()
    assert lines[0] == "# muse"
    assert lines[2].startswith("> ") and not lines[3].startswith(">")
    sections = _sections(text)
    assert list(sections) == ["Discovery", "Modalities", "Optional"]
    for section in sections.values():
        items = [line for line in section.splitlines() if line.startswith("- ")]
        assert items and all(line.startswith("- [") and "](" in line for line in items)
    # Links are relative: behind a TLS or Host-rewriting proxy a base derived
    # from the request would be wrong. Only the install line uses the base.
    assert "[Capabilities](/v1/capabilities)" in text
    assert "](http" not in text


def test_llms_txt_states_the_workflow():
    text = render_llms_txt(_doc([(_facts(), _state())]))
    head = text.split("## ", 1)[0]
    for needle in ("?modality=", "?model=", "loaded", "cold", "model"):
        assert needle in head, needle


def test_llms_txt_modalities_link_to_their_filtered_document():
    text = render_llms_txt(_doc([(_facts(), _state(last_cold_load_seconds=4.5))]))
    mods = _sections(text)["Modalities"]
    assert ("- [audio/speech](/llms.txt?modality=audio/speech):"
            " Text-to-speech.") in mods
    assert "Models: kokoro-82m" in mods
    mods = render_llms_txt(_doc([(_facts(), _state(last_cold_load_seconds=4.5))]),
                           modality="audio/speech")
    assert "kokoro-82m (good; cold, last load 4.5 s; ~0.5 GiB): Fast TTS." in mods


def test_llms_txt_marks_loaded_and_unservable_models():
    loaded = render_llms_txt(_doc([(_facts(), _state(loaded=True))]), modality="audio/speech")
    assert "kokoro-82m (good; loaded; ~0.5 GiB)" in loaded
    broken = render_llms_txt(_doc([(_facts(), _state(unservable_reason="too big"))]), modality="audio/speech")
    assert "kokoro-82m (good; unservable: too big; ~0.5 GiB)" in broken


def test_llms_txt_moves_modalities_without_models_to_optional():
    text = render_llms_txt(_doc([(_facts(), _state())]))
    sections = _sections(text)
    assert "audio/transcription" not in sections["Modalities"]
    assert "audio/transcription" in sections["Optional"]
    assert "POST /v1/audio/transcriptions" not in text


def test_llms_txt_marks_model_optional_routes():
    discovery = {"audio/speech": {**DISCOVERY["audio/speech"], "routes": [
        {**DISCOVERY["audio/speech"]["routes"][0], "model_optional": True}]}}
    doc = build_document(server=SERVER, discovery=discovery,
                         models=[(_facts(), _state())])
    assert "`POST /v1/audio/speech` (json; openai:audio.speech; model optional)" in \
        render_llms_txt(doc, modality="audio/speech")


def test_model_guide_targets_the_requested_id_even_when_the_example_omits_model():
    route = {"method": "POST", "path": "/completion", "model_optional": True,
             "request_content_type": "application/json", "example": {"prompt": "Hello"}}
    doc = build_document(
        server=SERVER, discovery={"chat/completion": {"routes": [route]}},
        models=[(_facts("chat+2", "chat/completion"), _state())], model="chat+2",
    )
    text = render_llms_txt(doc, full=True, model="chat+2")
    assert '"model": "chat+2"' in text
    assert "](/v1/capabilities?model=chat%2B2)" in text
    assert "](/llms.txt)" in text
    assert "model" not in doc["modalities"][0]["routes"][0]["example"]


@pytest.mark.parametrize("tag, caps, allowed, blocked", [
    ("3d/generation", {"supports_image_to_3d": True},
     "muse_generate_3d_from_image", "muse_generate_3d"),
    ("audio/generation", {"supports_sfx": False}, "muse_generate_music", "muse_generate_sfx"),
    ("audio/speech", {}, "muse_list_voices", "muse_save_voice"),
    ("audio/transcription", {"supports_translation": False}, "muse_transcribe", "muse_translate_audio"),
    ("image/generation", {"supports_reference_images": True}, "muse_edit_image", "muse_vary_image"),
    ("image/generation", {"supports_inpainting": True}, "muse_edit_image", "muse_vary_image"),
    ("image/cv", {"supports_detection": True}, "muse_detect_objects", "muse_estimate_depth"),
])
def test_model_guide_only_recommends_supported_calls(tag, caps, allowed, blocked):
    from muse.core.discovery import modality_discovery

    doc = build_document(
        server=SERVER, discovery=modality_discovery(), model="local",
        models=[(_facts("local", tag, caps=caps), _state())],
    )
    text = render_llms_txt(doc, full=True, model="local")
    assert f"MCP tool `{allowed}`" in text
    assert f"MCP tool `{blocked}`" not in text
    assert "unavailable for this model" in text
    assert "unavailable for this model" in render_llms_txt(doc, model="local")
    # The modality reference still documents the complete API.
    assert f"MCP tool `{blocked}`" in render_llms_txt(doc, full=True, modality=tag)


@pytest.mark.parametrize("tag, caps, kept, absent", [
    ("audio/speech", {"voices": ["af_heart"], "supports_saved_voices": True},
     '"voice": "<voice>"', "af_heart"),
    ("text/classification", {"supports_zero_shot": True, "supports_classification": False},
     '"model": "local"', "candidate_labels"),
    ("text/translation", {"source_language": "en", "target_language": "de"},
     '"target": "es"', '"target": "de"'),
])
def test_model_guide_inserts_only_the_model_id(tag, caps, kept, absent):
    # Muse fills in the model id and leaves every other choice to the caller.
    from muse.core.discovery import modality_discovery

    doc = build_document(
        server=SERVER, discovery=modality_discovery(), model="local",
        models=[(_facts("local", tag, caps=caps), _state())],
    )
    before = json.dumps(doc)
    examples = "\n".join(l for l in render_llms_txt(doc, full=True, model="local").splitlines()
                         if "JSON body" in l)
    assert '"model": "local"' in examples
    assert kept in examples
    assert absent not in examples
    assert json.dumps(doc) == before


@pytest.mark.parametrize("runtime, expected", [
    ("llama_server:LlamaServerModel", True),
    ("transformers_vlm:HFVisionLanguageModel", False),
])
def test_existing_chat_manifests_only_recommend_supported_raw_completions(runtime, expected):
    from muse.core.discovery import modality_discovery

    manifest = {
        "modality": "chat/completion", "capabilities": {},
        "backend_path": "muse.modalities.chat_completion.runtimes." + runtime,
    }
    facts = model_facts("chat", manifest, revision=_facts().revision, memory_gb=1)
    doc = build_document(
        server=SERVER, discovery=modality_discovery(), model="chat",
        models=[(facts, _state())],
    )
    assert doc["models"][0]["capabilities"]["supports_completions"] is expected
    text = render_llms_txt(doc, full=True, model="chat")
    assert "muse_chat" in text
    assert ("muse_complete" in text) is expected
    assert ('"n_predict"' in text) is expected
    assert manifest["capabilities"] == {}


def test_llms_txt_mcp_section_says_outputs_are_files():
    mcp = render_llms_txt(_doc([(_facts(), _state())])).split("### MCP", 1)[1]
    assert 'uvx --from "museq[mcp]>=1.2" muse mcp' in mcp
    assert "file" in mcp


def test_mcp_install_pins_the_server_release_line():
    assert server_block(version="0.70.1", node="n", base_url="u")["mcp"]["install"] \
        == 'uvx --from "museq[mcp]>=0.70" muse mcp'
    # A local or dev build may not be on PyPI: no pin.
    for version in ("0.71.0.dev0", "0.70.1+local", "0.0.0+unknown", "?"):
        assert server_block(version=version, node="n", base_url="u")["mcp"][
            "install"] == 'uvx --from "museq[mcp]" muse mcp'


def test_worker_app_serves_capabilities(tmp_path, monkeypatch):
    from muse.core.catalog import _reset_read_catalog_cache
    from muse.core.registry import ModalityRegistry
    from muse.core.server import create_app

    class FakeTTS:
        model_id = "fake-tts"

    monkeypatch.setenv("MUSE_CATALOG_DIR", str(tmp_path))
    _reset_read_catalog_cache()
    reg = ModalityRegistry()
    reg.register("audio/speech", FakeTTS(), manifest={
        "model_id": "fake-tts", "modality": "audio/speech",
        "hf_repo": "org/fake-tts", "description": "A fake voice.",
        "capabilities": {"voices": ["v1"], "n_threads": 4, "memory_gb": 0.25},
    })
    app = create_app(registry=reg, routers={"audio/speech": APIRouter()})
    client = TestClient(app)

    r = client.get("/v1/capabilities")
    assert r.status_code == 200
    doc = r.json()
    assert doc["object"] == "muse.capabilities"
    assert doc["server"]["mcp"]["env"]["MUSE_SERVER"] == "http://testserver"
    for url in doc["server"]["links"].values():
        assert client.get(url).status_code == 200, url
    assert [m["modality"] for m in doc["modalities"]] == ["audio/speech"]
    assert doc["modalities"][0]["models"] == ["fake-tts"]
    m = doc["models"][0]
    assert m["id"] == "fake-tts" and m["loaded"] is True
    assert m["summary"] == "A fake voice."
    assert m["capabilities"] == {"voices": ["v1"], "memory_gb": 0.25}
    assert m["memory_gb"] == 0.25
    assert m["queue_depth"] is None and m["last_cold_load_seconds"] is None

    assert client.get("/v1/capabilities", params={"model": "fake-tts"}).status_code == 200
    bad = client.get("/v1/capabilities", params={"model": "nope"})
    assert bad.status_code == 404
    assert bad.json()["error"]["code"] == "not_found"


def test_llms_txt_keeps_unservable_reasons_short():
    reason = "model files are missing; re-run `muse pull kokoro-82m` " + "x" * 200
    text = render_llms_txt(_doc([(_facts(), _state(unservable_reason=reason))]), modality="audio/speech")
    assert "kokoro-82m (good; unservable: model files are missing; ~0.5 GiB): Fast TTS." in text
    long = render_llms_txt(_doc([(_facts(), _state(unservable_reason="y" * 300))]), modality="audio/speech")
    assert "y" * 78 not in long and "..." in long


def test_model_line_states_facts_without_route_prose():
    # Route support is stated once, from data, by `requires_any`.
    facts = _facts("painter", "image/generation", caps={
        "supports_variations": False, "supports_img2img": False,
        "supports_inpainting": True, "supports_reference_images": False,
    })
    text = render_llms_txt(_doc([(facts, _state())]), modality="image/generation")
    assert "  - model painter (good; cold, last load 4.5 s; ~0.5 GiB): Fast TTS." in text


def test_llms_txt_renders_live_status_scheduling_and_route_caveats():
    audio_gen_disc = {
        "audio/generation": {
            "summary": "Music and SFX generation.",
            "use_for": [],
            "not_for": [],
            "routes": [
                {"method": "POST", "path": "/v1/audio/music", "request_content_type": "application/json"},
                {"method": "POST", "path": "/v1/audio/sfx", "request_content_type": "application/json"},
            ],
        },
    }
    ace = model_facts(
        "ace-step-v1-3.5b",
        {
            "modality": "audio/generation",
            "summary": "Music generator.",
            "quality_tier": "best",
            "capabilities": {"device": "cuda", "supports_music": True, "supports_sfx": False, "memory_gb": 8.0},
        },
        revision=ModelRevision(
            model_id="ace-step-v1-3.5b", revision=REV, components=(), artifacts_digest=None,
        ),
        memory_gb=8.0,
    )
    sa = model_facts(
        "stable-audio-open-1.0",
        {
            "modality": "audio/generation",
            "summary": "Music and SFX.",
            "quality_tier": "good",
            "capabilities": {"device": "cuda", "supports_music": True, "supports_sfx": True, "memory_gb": 6.0},
        },
        revision=ModelRevision(
            model_id="stable-audio-open-1.0", revision=REV, components=(), artifacts_digest=None,
        ),
        memory_gb=6.0,
    )
    doc = build_document(
        server=server_block(
            version="1.2.3",
            node="frodo",
            base_url="http://frodo:8000",
            logistics={
                "device": "cuda",
                "vram_total_gb": 12.0,
                "vram_free_gb": 5.5,
                "vram_headroom_gb": 1.5,
                "vram_usable_gb": 4.0,
                "ram_free_gb": 18.0,
                "in_flight_loads": ["flux2-klein-4b"],
            },
        ),
        discovery=audio_gen_disc,
        models=[
            (ace, _state(loaded=False, last_cold_load_seconds=18.2, pool="cuda")),
            (sa, _state(loaded=True, pool="cuda")),
        ],
    )
    text = render_llms_txt(doc, modality="audio/generation")
    assert "## Live Status & Scheduling" in text
    assert "GPU 12 GiB total, 5.5 GiB free (4 GiB usable after headroom)" in text
    assert "Loading right now: flux2-klein-4b" in text
    assert "Warm now: stable-audio-open-1.0 [cuda, 6 GiB]" in text
    assert "stable-audio-open-1.0 (good; loaded; ~6 GiB cuda): Music and SFX." in text
    assert "ace-step-v1-3.5b (best; cold, last load 18.2 s; ~8 GiB cuda): Music generator." in text
    # Id order, not residency or tier order.
    assert text.index("model ace-step-v1-3.5b") < text.index("model stable-audio-open-1.0")


@pytest.mark.parametrize("policy,rule", [
    ("lru", "least recently used"),
    ("fewest", "unload fewer idle models"),
])
def test_llms_txt_describes_the_active_eviction_policy(policy, rule):
    doc = _doc([(_facts(), _state(loaded=True))])
    doc["server"]["logistics"] = {"eviction_policy": policy}
    for full in (False, True):
        text = render_llms_txt(doc, full=full)
        assert f"`{policy}`" in text
        assert rule in text
        if policy == "fewest":
            assert "LRU evictions" not in text


def test_llms_txt_folds_model_summaries_to_one_whole_line():
    long = "Line one of a summary\nthat wraps " + "word " * 60
    facts = _facts()
    facts = ModelFacts(**{**facts.__dict__, "notes": ModelNotes(long, (), (), "good")})
    line = next(l for l in render_llms_txt(_doc([(facts, _state())]), modality="audio/speech").splitlines()
                if "kokoro-82m (" in l)
    summary = line.split("): ", 1)[1]
    assert summary == " ".join(long.split())


def _many(n, modality="audio/speech"):
    tiers = ["draft", "good", "best", None]
    out = []
    for i in range(n):
        f = _facts(f"m{i:03d}", modality)
        f = ModelFacts(**{**f.__dict__, "notes": ModelNotes(
            "A summary that is fairly long and descriptive. " * 4, (), (),
            tiers[i % 4])})
        out.append((f, _state(loaded=(i % 97 == 5))))
    return out


def test_llms_txt_lists_every_model_in_id_order():
    # The index names every model on one line; a modality filter shows
    # every model's detail. Neither ranks nor hides any model.
    ids = [f"m{i:03d}" for i in range(20)]
    index = _sections(render_llms_txt(_doc(_many(20))))["Modalities"]
    assert f"Models: {', '.join(ids)}" in index
    assert "more" not in index and "  - model " not in index
    text = render_llms_txt(_doc(_many(20)), modality="audio/speech")
    model_lines = [l for l in _sections(text)["Modalities"].splitlines()
                   if l.startswith("  - model ")]
    assert [l.split()[2] for l in model_lines] == ids


def test_llms_txt_lists_unservable_and_all_live_models():
    models = [(_facts(f"blocked-{i:02d}"), _state(unservable_reason="missing files"))
              for i in range(12)]
    models.append((_facts("z-usable"), _state()))
    expected = ", ".join([f"blocked-{i:02d}" for i in range(12)] + ["z-usable"])
    assert f"Models: {expected}" in render_llms_txt(_doc(models))
    many = _doc([(_facts(f"warm-{i:03d}"), _state(loaded=True)) for i in range(200)])
    many["server"]["logistics"] = {"in_flight_loads": [f"pending-{i}" for i in range(200)]}
    for full in (False, True):
        text = render_llms_txt(many, full=full)
        assert "warm-199" in text.split("Warm now: ", 1)[1].splitlines()[0]
        assert "pending-199" in text.split("Loading right now: ", 1)[1].splitlines()[0]
        assert " more" not in text


def test_llms_txt_index_names_every_model_of_a_huge_catalog():
    models = _many(250, "audio/speech") + _many(250, "audio/transcription")
    models = [(ModelFacts(**{**f.__dict__, "id": f"{f.modality.split('/')[1][:5]}-{f.id}"}), s)
              for f, s in models]
    text = render_llms_txt(_doc(models))
    mods = _sections(text)["Modalities"]
    assert "  - model " not in mods  # detail lives behind the modality link
    for f, _ in models:
        assert text.count(f.id + ",") + text.count(f.id + "\n") == 1, f.id


def _voice_options(n):
    return {"voices": {"count": n, "categories": [{"path": "narrator", "count": n}],
                       "items": [{"name": f"v{i}"} for i in range(n)],
                       "list_route": "/v1/audio/speech/voices?model=kokoro-82m"}}


def test_unfiltered_options_are_capped_to_a_sample():
    doc = _doc([(_facts(), _state())], options={"kokoro-82m": _voice_options(12)})
    v = doc["models"][0]["options"]["voices"]
    assert "items" not in v and [s["name"] for s in v["sample"]] == [f"v{i}" for i in range(10)]
    assert v["count"] == 12 and v["list_route"].endswith("model=kokoro-82m")
    assert v["categories"] == [{"path": "narrator", "count": 12}]


@pytest.mark.parametrize("flt", [{"model": "kokoro-82m"}, {"modality": "audio/speech"}])
def test_filtered_options_are_complete(flt):
    doc = _doc([(_facts(), _state())], options={"kokoro-82m": _voice_options(12)}, **flt)
    v = doc["models"][0]["options"]["voices"]
    assert len(v["items"]) == 12 and "sample" not in v


def test_options_do_not_alias_the_callers_dict():
    opts = {"kokoro-82m": _voice_options(2)}
    doc = _doc([(_facts(), _state())], options=opts, model="kokoro-82m")
    doc["models"][0]["options"]["voices"]["items"].clear()
    assert len(opts["kokoro-82m"]["voices"]["items"]) == 2


# --- q matches what a model is for, and the operator's note ---------------

def _query_models():
    whisper = ModelFacts(
        id="whisper-base", modality="audio/transcription", hf_repo="openai/whisper-base",
        license="MIT", revision=ModelRevision("whisper-base", REV, (), None),
        notes=ModelNotes("Transcripts.", ("multilingual",), ("slow on CPU",), "good"),
        capabilities={}, memory_gb=0.5,
    )
    return [(_facts(), _state()), (whisper, _state())]


@pytest.mark.parametrize("q, expected", [
    ("fast tts", ["kokoro-82m"]),          # summary
    ("english", ["kokoro-82m"]),           # limits
    ("multilingual", ["whisper-base"]),    # strengths
    ("WHISPER", ["whisper-base"]),         # id, case-insensitive
    ("nothing-matches", []),
])
def test_q_matches_summary_strengths_limits(q, expected):
    doc = _doc(_query_models(), q=q, notes={})
    assert [m["id"] for m in doc["models"]] == expected


def test_q_matches_operator_note_passed_in():
    doc = _doc(_query_models(), q="dialogue", notes={"whisper-base": "Good for dialogue."})
    assert [m["id"] for m in doc["models"]] == ["whisper-base"]
    assert doc["models"][0]["operator_note"] == "Good for dialogue."


def test_operator_notes_read_from_file_when_not_passed(tmp_path, monkeypatch):
    from muse.core import config
    from pathlib import Path

    path = Path(config.get("paths.catalog_dir"))
    path.mkdir(parents=True, exist_ok=True)
    (path / "public-model-notes.json").write_text('{"kokoro-82m": "Use for games."}')
    doc = _doc(_query_models(), q="games")
    assert [m["id"] for m in doc["models"]] == ["kokoro-82m"]
    assert doc["models"][0]["operator_note"] == "Use for games."
    assert "operator_note" not in _doc(_query_models(), notes={})["models"][0]


def test_llms_txt_renders_full_operator_note():
    note = "Operator text. " * 60  # longer than the old 500-char cut
    doc = _doc(_query_models(), notes={"kokoro-82m": note})
    text = render_llms_txt(doc, modality="audio/speech")
    assert "Operator note: " + " ".join(note.split()) in text
    assert "Operator opinion" not in text


def test_llms_txt_index_surfaces_unservable_models_without_hiding_them():
    """The short /llms.txt index flags unservable models up front in Live Status
    so agents do not mistake phantom catalog rows for ready models."""
    models = [
        (_facts("healthy-tts"), _state()),
        (_facts("phantom-tts"), _state(
            unservable_reason="model files are missing; re-run `muse pull phantom-tts`",
        )),
    ]
    text = render_llms_txt(_doc(models))
    assert "Models: healthy-tts, phantom-tts" in text
    assert "### Live Status & Scheduling" in text
    assert "- Unservable (cannot serve requests): phantom-tts (model files are missing)" in text
