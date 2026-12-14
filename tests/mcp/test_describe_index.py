"""The large-document index keeps facts an agent needs to choose a model."""
from __future__ import annotations

from muse.mcp.generated import LARGE_JSON_CHARS, call_describe
from muse.mcp.server import _resource_description


class _Client:
    def __init__(self, doc):
        self.doc = doc

    def capabilities(self, modality=None, model=None):
        return self.doc


def _big_doc():
    models = [
        {"id": "noted", "modality": "audio/speech", "license": "MIT",
         "quality_tier": "good", "summary": "Fast TTS", "loaded": False,
         "operator_note": "Best for dialogue here.", "unservable_reason": None},
        {"id": "broken", "modality": "audio/speech", "license": "MIT",
         "quality_tier": None, "summary": "Big TTS", "loaded": False,
         "unservable_reason": "model files are missing"},
    ]
    return {"server": {}, "modalities": [], "models": models,
            "padding": "x" * (LARGE_JSON_CHARS + 10)}


def test_index_keeps_operator_note_and_unservable_reason(media_env):
    blocks = call_describe(_Client(_big_doc()), {})
    doc = blocks[1]["data"]
    assert "written_to" in doc
    by_id = {m["id"]: m for m in doc["models"]}
    assert by_id["noted"]["operator_note"] == "Best for dialogue here."
    assert "unservable_reason" not in by_id["noted"]
    assert by_id["broken"]["unservable_reason"] == "model files are missing"
    assert "operator_note" not in by_id["broken"]


def test_resource_description_carries_operator_note():
    assert _resource_description({"summary": "Fast TTS", "operator_note": "Mine."}) \
        == "Fast TTS\nOperator note: Mine."
    assert _resource_description({"summary": "Fast TTS"}) == "Fast TTS"
    assert _resource_description({"modality": "audio/speech"}) == "audio/speech"
