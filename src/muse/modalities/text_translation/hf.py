"""HF resolver plugin for text/translation.

Sniffs the `translation` task (pipeline_tag or tag), plus the two
translation-only transformers architectures read from the repo's config:
`marian` (opus-mt) and `m2m_100` (M2M100 and NLLB). The repo name is never
consulted; a madlad (T5) or other seq2seq translator that carries no
`translation` task needs `--modality text/translation`.

Disambiguation vs text/summarization's plugin:

  (a) both the `summarization` and the `translation` task -> claimed here
      iff the config architecture is a translation-only one.
  (b) `summarization` WITHOUT `translation` -> never claimed here: an
      explicit, unambiguous summarization task wins.
  (c) otherwise -> claimed iff the `translation` task is present or the
      architecture is a translation-only one.

Priority 109, one below the 110 tier (text/summarization and others), so
this sniff runs first and rule (a) is reachable; it returns False for any
repo it does not recognize, so nothing else in the 110 tier loses a repo.

An opus-mt (marian) model translates one fixed pair. Its tokenizer config
declares the pair (`source_lang` / `target_lang`), which resolve reads
into `source_language` / `target_language`.

Loaded via single-file import; no relative imports. See
docs/HF_PLUGINS.md for authoring rules.
"""
from __future__ import annotations

from typing import Any

from muse.core.hf_plugin_helpers import (
    hf_has_task,
    hf_model_type,
    read_repo_json,
)
from muse.modalities._common.hf_plugin_helpers import (
    simple_plugin,
    transformers_patterns,
)


_RUNTIME_PATH = (
    "muse.modalities.text_translation.runtimes.hf_translation"
    ":TranslationRuntime"
)
_PIP_EXTRAS = ("torch>=2.1.0", "transformers>=4.36.0", "sentencepiece")

# transformers model_type values whose architecture only translates.
_TRANSLATION_MODEL_TYPES = frozenset({"marian", "m2m_100"})


def _translation_architecture(info: Any) -> bool:
    return hf_model_type(info) in _TRANSLATION_MODEL_TYPES


def _sniff(info: Any) -> bool:
    architecture = _translation_architecture(info)
    has_summarization = hf_has_task(info, "summarization")
    has_translation = hf_has_task(info, "translation")
    if has_summarization and has_translation:
        return architecture  # (a)
    if has_summarization:
        return False  # (b)
    return has_translation or architecture  # (c)


def _marian_pair(
    repo_id: str, revision: str | None, info: Any = None,
) -> tuple[str, str] | None:
    """The fixed (source, target) pair a Marian tokenizer config declares."""
    config: dict[str, Any] | None = None
    if info is not None and getattr(info, "_is_local", False) is True:
        local_json = getattr(info, "_local_json", None) or {}
        config = local_json.get("tokenizer_config.json") or {}
    else:
        config = read_repo_json(repo_id, "tokenizer_config.json", revision=revision) or {}
    src, tgt = config.get("source_lang"), config.get("target_lang")
    if isinstance(src, str) and src and isinstance(tgt, str) and tgt:
        return src, tgt
    return None


def _capabilities(repo_id: str, info: Any, revision: str | None) -> dict[str, Any]:
    capabilities: dict[str, Any] = {"device": "auto"}
    if hf_model_type(info) == "marian":
        # Without a declared pair the runtime refuses to load an opus-mt
        # model, so a pull without one fails at its probe, naming the
        # missing source_language / target_language.
        pair = _marian_pair(repo_id, revision, info)
        if pair is not None:
            capabilities["source_language"], capabilities["target_language"] = pair
    return capabilities


HF_PLUGIN = simple_plugin(
    modality="text/translation",
    runtime_path=_RUNTIME_PATH,
    pip_extras=_PIP_EXTRAS,
    # 109: one below the 110 tier so this sniff runs before
    # text/summarization's and rule (a) is reachable.
    priority=109,
    sniff=_sniff,
    description="Translation model",
    capabilities=_capabilities,
    # Tokenizer artifacts vary by family (m2m100/nllb, opus-mt, madlad).
    allow_patterns=transformers_patterns(
        "tokenizer*",
        "spiece.model",
        "sentencepiece.bpe.model",
        "source.spm",
        "target.spm",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
        "added_tokens.json",
        "generation_config.json",
    ),
    search_tag="translation",
)
