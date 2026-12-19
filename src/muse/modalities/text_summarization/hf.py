"""HF resolver plugin for seq2seq summarizers.

Sniffs HF repos with the `summarization` task tag. The plugin only
covers BART/PEGASUS/T5-shape summarizers via AutoModelForSeq2SeqLM.
Chat-style summarizers (Qwen-summarize, Llama-summarize) belong in the
chat/completion modality.

Whether a summarizer was tuned on dialog is not in the repo metadata, so
`supports_dialog_summarization` is set only by curated entries.

Priority 110: matches embedding/text. The `summarization` tag is
specific enough that no other plugin should claim it; we don't need
extra specificity. Wins over text/classification (200, catch-all),
loses to file-pattern plugins at 100 (GGUF, faster-whisper, diffusers).

Loaded via single-file import; no relative imports. See
docs/HF_PLUGINS.md for authoring rules.
"""
from __future__ import annotations

from muse.core.hf_plugin_helpers import hf_has_task
from muse.modalities._common.hf_plugin_helpers import (
    simple_plugin,
    transformers_patterns,
)


_RUNTIME_PATH = (
    "muse.modalities.text_summarization.runtimes.bart_seq2seq:BartSeq2SeqRuntime"
)
_PIP_EXTRAS = ("torch>=2.1.0", "transformers>=4.36.0")
_capabilities = {
    "device": "auto",
    "default_length": "medium",
    "default_format": "paragraph",
    "memory_gb": 1.5,
    "max_input_tokens": 1024,
}


HF_PLUGIN = simple_plugin(
    modality="text/summarization",
    runtime_path=_RUNTIME_PATH,
    pip_extras=_PIP_EXTRAS,
    # 110: matches embedding/text's tier. Wins over text/classification
    # (200, catch-all). Loses to file-pattern plugins at 100.
    priority=110,
    sniff=lambda info: hf_has_task(info, "summarization"),
    description="Seq2seq summarizer",
    capabilities=_capabilities,
    # BART tokenizer needs vocab.json + merges.txt; PEGASUS/T5 need spiece.model.
    allow_patterns=transformers_patterns(
        "tokenizer*",
        "spiece.model",
        "merges.txt",
        "vocab.json",
    ),
    search_tag="summarization",
)
