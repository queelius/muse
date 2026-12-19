"""HF resolver plugin for audio/classification.

Sniffs the `audio-classification` task (the repo's `pipeline_tag` or a
tag). The repo name is never consulted. Priority 110 (the same tier as
image/cv and embedding/text; audio/embedding is 105).
"""
from __future__ import annotations

from muse.core.hf_plugin_helpers import hf_has_task
from muse.modalities._common.hf_plugin_helpers import (
    simple_plugin,
    transformers_patterns,
)


_RUNTIME_PATH = (
    "muse.modalities.audio_classification.runtimes.hf_audio_classifier"
    ":HFAudioClassifier"
)
_PIP_EXTRAS = ("torch>=2.1.0", "transformers>=4.40.0", "librosa>=0.10.0")
_capabilities = {"device": "auto"}


HF_PLUGIN = simple_plugin(
    modality="audio/classification",
    runtime_path=_RUNTIME_PATH,
    pip_extras=_PIP_EXTRAS,
    priority=110,
    sniff=lambda info: hf_has_task(info, "audio-classification"),
    description="Audio classifier",
    capabilities=_capabilities,
    # Feature extractor config + tokenizer (some models have both).
    allow_patterns=transformers_patterns(
        "preprocessor_config.json",
        "feature_extractor_config.json",
        "tokenizer*",
        "vocab.json",
    ),
    search_tag="audio-classification",
)
