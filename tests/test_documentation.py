"""Keep the public inventories and copyable examples current."""
from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from muse.core.config import SETTINGS
from muse.core.discovery import discover_hf_plugins, discover_models, modality_discovery

ROOT = Path(__file__).resolve().parents[1]


def _write_example(guide: str, path: Path) -> None:
    doc = (ROOT / "docs" / guide).read_text(encoding="utf-8")
    code = doc.split("```python\n", 1)[1].split("\n```", 1)[0]
    path.write_text(code, encoding="utf-8")


def test_example_model_is_discoverable_and_runs_without_weights(tmp_path):
    _write_example("MODEL_SCRIPTS.md", tmp_path / "text_stats.py")
    demo = discover_models([tmp_path])["text-stats-demo"]
    assert demo.manifest["weights"] == "none"
    model = demo.model_class(hf_repo=None, local_dir=tmp_path, device="cpu")
    assert model.embed("Muse 12").embeddings == [[7.0, 2.0, 2.0]]


def test_hf_plugin_example_downloads_the_resolved_commit(tmp_path, monkeypatch):
    from muse.core.resolvers_hf import HFResolver

    plugin = tmp_path / "my_modality"
    plugin.mkdir()
    _write_example("HF_PLUGINS.md", plugin / "hf.py")
    download = Mock(return_value=str(tmp_path))
    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    resolver = HFResolver(plugins=discover_hf_plugins([tmp_path]))
    info = SimpleNamespace(sha="a" * 40, tags=["my-task-tag"], siblings=[])
    monkeypatch.setattr(resolver, "_repo_info", lambda *a, **kw: info)
    resolved = resolver.resolve("hf://example/repo")
    assert resolved.download(tmp_path) == tmp_path
    assert download.call_args.kwargs["revision"] == info.sha
    assert tuple(download.call_args.kwargs["allow_patterns"]) == resolved.allow_patterns


def test_public_json_examples_parse():
    for path in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]:
        doc = path.read_text(encoding="utf-8")
        for block in re.finditer(r"^```json\n(.*?)^```", doc, re.M | re.S):
            try:
                json.loads(block[1])
            except json.JSONDecodeError as exc:
                line = doc.count("\n", 0, block.start(1)) + exc.lineno
                raise AssertionError(f"{path}:{line} {exc.msg}") from exc


def test_readme_indexes_bundled_inference_routes():
    docs = (ROOT / "README.md").read_text(encoding="utf-8")
    index = docs.split("### Inference and voice management", 1)[1].split("### Admin", 1)[0]
    rows = re.findall(r"^\| `([^`]+)` \| ([^|]+) \|", index, re.MULTILINE)
    documented = {
        tag: set(re.findall(r"`([A-Z]+) (/[^\s`]+)`", calls))
        for tag, calls in rows
    }
    bundled = modality_discovery([ROOT / "src/muse/modalities"])
    assert documented == {
        tag: {(route["method"], route["path"]) for route in declaration["routes"]}
        for tag, declaration in bundled.items()
    }


def test_config_guide_lists_registered_settings_and_defaults():
    docs = (ROOT / "docs/CONFIG.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| `([\w.]+)` \| `(MUSE_\w+)` \| (\S+)", docs, re.MULTILINE)
    inventory = {}
    for key, env, default in rows:
        value = default.strip("`")
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            pass  # Unquoted strings such as auto or ~/.muse.
        inventory[key] = (env, value)
    assert inventory == {s.key: (s.env, s.default) for s in SETTINGS}
