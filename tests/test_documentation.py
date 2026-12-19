"""Keep the public inventories, links, routes, CLI references and copyable examples current."""
from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import typer

from muse.admin.spec import ADMIN_OPS
from muse.cli import app as cli_app
from muse.core import config
from muse.core.auth import endpoint_universe
from muse.core.config import SETTINGS
from muse.core.discovery import discover_hf_plugins, discover_models, modality_discovery

ROOT = Path(__file__).resolve().parents[1]


def _living_docs(*, include_history: bool = True) -> list[Path]:
    docs = [
        ROOT / "README.md",
        ROOT / "CLAUDE.md",
        ROOT / "GEMINI.md",
        ROOT / "AGENTS.md",
        *sorted((ROOT / "docs").glob("*.md")),
    ]
    if not include_history:
        docs = [p for p in docs if p.name != "HISTORY.md"]
    return docs


def _strip_fenced_blocks(text: str) -> str:
    return re.sub(r"^```.*?^```", "", text, flags=re.M | re.S)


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


def test_readme_admin_table_matches_admin_ops():
    docs = (ROOT / "README.md").read_text(encoding="utf-8")
    admin_section = docs.split("### Admin endpoints", 1)[1].split("Use `warmup`", 1)[0]
    rows = re.findall(r"^\| `([A-Z]+) (/[^`]+)` \| `(muse [^`]+)` \|", admin_section, re.M)
    documented = {(method, path, cmd) for method, path, cmd in rows}
    live = {(op.method, op.path, " ".join(("muse", *op.cli_path))) for op in ADMIN_OPS}
    assert documented == live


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


def test_living_docs_relative_links_exist():
    broken: list[tuple[str, str]] = []
    for doc in _living_docs(include_history=True):
        text = _strip_fenced_blocks(doc.read_text(encoding="utf-8"))
        for match in re.finditer(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)", text):
            target = match.group(1)
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            rel = target.split("#", 1)[0]
            if not rel:
                continue
            if not (doc.parent / rel).resolve().exists():
                broken.append((str(doc.relative_to(ROOT)), target))
    assert broken == [], f"broken relative markdown links: {broken}"


def _route_matches_template(candidate: str, template: str) -> bool:
    c_segs = [seg for seg in candidate.strip("/").split("/") if seg]
    t_segs = [seg for seg in template.strip("/").split("/") if seg]
    if len(c_segs) != len(t_segs):
        return False
    for c_seg, t_seg in zip(c_segs, t_segs):
        if t_seg.startswith("{") and t_seg.endswith("}"):
            continue
        if c_seg != t_seg:
            return False
    return True


def test_living_docs_routes_exist(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSE_CATALOG_DIR", str(tmp_path))
    monkeypatch.delenv("MUSE_CONFIG", raising=False)
    config.reset_config()
    try:
        registered = {ep.path for ep in endpoint_universe()}
    finally:
        config.reset_config()

    route_re = re.compile(
        r"(?<![A-Za-z0-9_.-])(/(?:v1/[A-Za-z0-9_./{}$<>-]+|llms[A-Za-z0-9_.-]*))"
    )
    unknown: list[tuple[str, str]] = []
    for doc in _living_docs(include_history=False):
        text = doc.read_text(encoding="utf-8")
        spans = [m.group(1) for m in re.finditer(r"`([^`\n]+)`", _strip_fenced_blocks(text))]
        for block in re.finditer(r"^```(?:bash|sh|shell)\n(.*?)^```", text, re.M | re.S):
            spans.extend(block.group(1).splitlines())
        for span in spans:
            for rm in route_re.finditer(span):
                raw = rm.group(1).rstrip(".,;:'\")")
                if "*" in raw or raw.endswith("/"):
                    continue
                normalized = re.sub(r"(?:<[^>]+>|\$[A-Za-z0-9_]+|\$\{[^}]+\})", "{p}", raw)
                clean = normalized.split("?", 1)[0].rstrip("/") or "/"
                if clean in registered:
                    continue
                if any(_route_matches_template(clean, tmpl) for tmpl in registered):
                    continue
                unknown.append((str(doc.relative_to(ROOT)), raw))
    assert sorted(set(unknown)) == [], f"unknown routes referenced in living docs: {sorted(set(unknown))}"


def test_living_docs_cli_commands_exist():
    click_root = typer.main.get_command(cli_app)
    top_cmds = click_root.commands
    group_subcmds = {
        name: set(cmd.commands)
        for name, cmd in top_cmds.items()
        if hasattr(cmd, "commands")
    }

    def _invalid_invocations(snippet: str) -> list[str]:
        bad: list[str] = []
        for part in re.split(r"\s*(?:&&|;)\s*", snippet):
            part = re.sub(
                r"^(?:[$#]\s+)?(?:[A-Z0-9_]+=(?:'[^']*'|\"[^\"]*\"|\S+)\s+)*",
                "",
                part.strip(),
            )
            uvx_match = re.search(r"\bmuse\s+([a-z][a-z0-9_-]*)(.*)$", part)
            if part.startswith("muse "):
                match = re.match(r"^muse\s+([a-z][a-z0-9_-]*)(.*)$", part)
            elif "uvx" in part and uvx_match:
                match = uvx_match
            else:
                continue
            if not match:
                continue
            verb, rest = match.group(1), match.group(2).strip()
            if verb not in top_cmds:
                bad.append(f"muse {verb}")
                continue
            if verb in group_subcmds and rest and not rest.startswith(("-", "<", "[")):
                if (
                    "|" in rest
                    and "'" not in rest
                    and '"' not in rest
                    and not re.search(r"\|\s*(?:jq|grep|head|tail|tee|wc|sort|awk|sed)\b", rest)
                ):
                    sub_tokens = [
                        tok.strip().split()[0]
                        for tok in re.split(r"\s*\\?\|\s*", rest)
                        if tok.strip()
                    ]
                else:
                    sub_tokens = [rest.split()[0]]
                for sub in sub_tokens:
                    if sub == "..." or sub.startswith(("-", "<", "[", "{")):
                        continue
                    cleaned = sub.rstrip(".,;:")
                    if cleaned and cleaned not in group_subcmds[verb]:
                        bad.append(f"muse {verb} {cleaned}")
        return bad

    unknown: list[tuple[str, str]] = []
    for doc in _living_docs(include_history=False):
        text = doc.read_text(encoding="utf-8")
        for m in re.finditer(r"`(muse [^`\n]+)`", _strip_fenced_blocks(text)):
            for err in _invalid_invocations(m.group(1)):
                unknown.append((str(doc.relative_to(ROOT)), err))
        for block in re.finditer(r"^```(?:bash|sh|shell)\n(.*?)^```", text, re.M | re.S):
            for line in block.group(1).splitlines():
                cleaned_line = line.split("#", 1)[0].strip()
                if cleaned_line:
                    for err in _invalid_invocations(cleaned_line):
                        unknown.append((str(doc.relative_to(ROOT)), err))
    assert sorted(set(unknown)) == [], f"unknown CLI commands in living docs: {sorted(set(unknown))}"
