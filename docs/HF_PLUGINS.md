# Authoring HF resolver plugins

A plugin teaches muse's HF resolver how to recognize, resolve, and
search a particular model shape on Hugging Face. A modality can contribute
one `hf.py` module. Muse discovers these files when building the resolver.

## File location

`src/muse/modalities/<name>/hf.py` (bundled) or `<MUSE_MODALITIES_DIR>/<name>/hf.py` (user-contributed).

## The plugin contract

Top-level `HF_PLUGIN: dict` with these keys:

| Key | Type | Purpose |
|---|---|---|
| `modality` | `str` | MIME tag (must match the modality's `MODALITY` constant) |
| `runtime_path` | `str` | `"muse.modalities.X.runtimes.Y:Cls"` |
| `pip_extras` | `tuple[str, ...]` | per-model venv install args |
| `system_packages` | `tuple[str, ...]` | apt/brew packages required (may be empty) |
| `priority` | `int` | lower checked first; 100 for specific shapes, 200+ for tag-only catch-alls |
| `sniff` | `Callable[[info], bool]` | True iff this plugin claims `info` |
| `resolve` | `Callable[[repo_id, variant, info], ResolvedModel]` | build manifest + download closure |
| `search` | `Callable[[api, query, *, sort, limit], Iterable[SearchResult]]` | yield rows for `muse search` |
| `pinned_revision` (optional) | `Callable[[repo_id], str \| None]` | the reviewed 40-character commit for a repo the runtime supports only at that commit; the resolver fetches it when no `--revision` is given and refuses a revision that resolves elsewhere |

## Authoring rules

Decide only from deterministic metadata: `pipeline_tag` and tags
(`hf_has_task`, `hf_tags`), sibling file names (`hf_sibling_names`), the
transformers config (`hf_model_type`, `hf_architectures`), the diffusers
pipeline class (`diffusers_pipeline_class`) and repo JSON files read with
`read_repo_json`. Never match substrings of the repository name, in
`sniff`, `resolve` or a search filter. When metadata cannot decide,
return False from `sniff`; the resolver then fails and asks the caller for
`--modality`. An exact, reviewed repo-id table is acceptable when a
runtime only supports specific repos (see `model_3d_generation/hf.py`).

For capabilities, read the value from the repo's config, leave it out when
the runtime detects it at load or the probe measures it, and put anything
else in the curated entry. Do not invent defaults from a name.

Muse loads `hf.py` directly with `spec_from_file_location`. The modality
package's `__init__.py` does not run first. Use absolute imports from the
standard library, `huggingface_hub` and lightweight helpers such as
`muse.core.resolvers` or `muse.core.hf_plugin_helpers`. A relative import
has no package context. Importing a sibling by its full path can pull in
FastAPI or model dependencies that a CLI-only installation lacks.

### Preserve the resolved commit

Read `hf_commit_revision(info)` and set `manifest["revision"]` to that
exact commit. Supply the same revision to the download call. The resolver
checks the repository ID and revision before the pull can proceed. For
one repository it supplies the primary artifact receipt automatically.
For multiple sources, return `artifact_provenance` with the repository,
immutable revision and destination subdirectory for every artifact.
Keep `allow_patterns` in sync with the download so cache seeding can
skip unrelated files.

## Priority conventions

| Range | When to use |
|---|---|
| 100 | File-pattern + tag (very specific). Examples: GGUF (`.gguf` siblings), CT2 (model.bin + config.json + ASR tag) |
| 110 | Tag OR config-file (medium-specific). Example: sentence-transformers |
| 200 | Tag-only (broad catch-all). Example: text-classification |

When several plugins match a repo, the lowest numeric priority wins.
Modality tag breaks ties alphabetically. An explicit modality, from a
curated entry or `muse pull --modality`, selects the matching plugin
directly and skips `sniff`. `resolve` must still refuse a repo its runtime
cannot serve.

## Example skeleton

Replace the task tag, modality, dependencies and runtime path with the
ones for your model family. The example handles a single repository.

```python
"""HF resolver plugin for <my modality>."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

from huggingface_hub import HfApi, snapshot_download

from muse.core.hf_plugin_helpers import (
    hf_model_id, hf_repo_license, hf_tag_search, transformers_allow_patterns,
)
from muse.core.resolvers import ResolvedModel, ResolverError, SearchResult, hf_commit_revision


_RUNTIME_PATH = "muse.modalities.my_modality.runtimes.my_runtime:MyModel"
_PIP_EXTRAS = ("my-dep>=1.0",)


def _sniff(info) -> bool:
    tags = getattr(info, "tags", None) or []
    return "my-task-tag" in tags


def _resolve(repo_id: str, variant: str | None, info) -> ResolvedModel:
    revision = hf_commit_revision(info)
    if revision is None:
        raise ResolverError(f"Missing commit for {repo_id}")
    manifest = {
        "model_id": hf_model_id(repo_id),
        "modality": "my/modality",
        "hf_repo": repo_id,
        "revision": revision,
        "description": f"My modality: {repo_id}",
        "license": hf_repo_license(info),
        "pip_extras": list(_PIP_EXTRAS),
        "system_packages": [],
        "capabilities": {},
    }
    # fp16 safetensors when present, else safetensors; *.bin only when the
    # repo has no safetensors at all.
    allow_patterns = transformers_allow_patterns(info)

    def _download(cache_root: Path) -> Path:
        return Path(snapshot_download(
            repo_id=repo_id, revision=revision, allow_patterns=allow_patterns,
            cache_dir=str(cache_root) if cache_root else None,
        ))
    return ResolvedModel(
        manifest=manifest, backend_path=_RUNTIME_PATH, download=_download,
        # Lets the pull seed only these files from the shared HF cache.
        allow_patterns=tuple(allow_patterns),
    )


def _search(api: HfApi, query: str, *, sort: str, limit: int) -> Iterable[SearchResult]:
    return hf_tag_search(
        api, query, sort=sort, limit=limit, tag="my-task-tag", modality="my/modality",
    )


HF_PLUGIN = {
    "modality": "my/modality",
    "runtime_path": _RUNTIME_PATH,
    "pip_extras": _PIP_EXTRAS,
    "system_packages": (),
    "priority": 100,
    "sniff": _sniff,
    "resolve": _resolve,
    "search": _search,
}
```

## Testing

Each plugin should ship a `tests/modalities/<name>/test_hf_plugin.py`
covering:
- `HF_PLUGIN` has all required keys (`REQUIRED_HF_PLUGIN_KEYS` in
  `muse.core.discovery`)
- metadata correctness (modality, runtime_path, priority)
- `sniff` returns True on a positive synthetic info; False on a negative
- `resolve` returns a `ResolvedModel` whose manifest and downloader share the commit in `info.sha`
- `search` yields `SearchResult` instances with the right modality tag

Use `unittest.mock.MagicMock` for `info` and `api`; no real network
calls in unit tests.
