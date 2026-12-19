"""`github://` packages: the `muse.yaml` header, the provider and the install.

Every test builds a local git repository and points the one network seam,
`python_sources.fetch_remote`, at it; nothing contacts GitHub. Git runs
through muse's owned-command runner, in the fixtures as in the code.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from muse.core import discovery, packages, python_sources
from muse.core.catalog import _read_catalog, known_models, load_backend, pull, remove
from muse.core.catalog_models import _reset_known_models_cache
from muse.core.catalog_store import ModelIdConflictError, _reset_read_catalog_cache
from muse.core.owned_command import _run_owned
from muse.core.package_header import HeaderError, parse_header
from muse.core.resolvers import (
    ResolverError,
    RevisionError,
    UnsupportedOptionError,
    builtin_providers,
    resolve,
)
from muse.core.resolvers_github import parse_github_uri


HEADER = """\
packages:
  - id: echo-tools
    model:
      model_id: echo-tools
      modality: audio/process
      path: echo_tools
      entry: echo_tools.model:Model
      requirements: ["numpy"]
      weights: none
      description: Echoes its input
      license: MIT
      quality_tier: good
      capabilities: {memory_gb: 0.1, device: cpu}
  - id: shout
    model:
      model_id: shout
      modality: text/shout
      path: shout
      entry: shout.model:Model
      weights: none
      capabilities: {memory_gb: 0.1, device: cpu}
    modality:
      path: mods/text_shout
"""

MODEL_PY = """\
class Model:
    def __init__(self, *, hf_repo, local_dir, model_id, device="cpu", **kwargs):
        self.model_id = model_id
        self.local_dir = local_dir
        self.device = device

    def shout(self, text):
        return text.upper() + "!"
"""

MODALITY_INIT = '''\
from .routes import build_router

MODALITY = "text/shout"

DISCOVERY = {
    "summary": "Shouts text back.",
    "use_for": ["shouting"],
    "not_for": ["whispering"],
    "routes": [{
        "method": "POST",
        "path": "/v1/text/shout",
        "request_content_type": "application/json",
        "response_content_type": "application/json",
        "compat": None,
        "mcp_tool": "muse_shout",
        "file_fields": [],
        "media_fields": [],
        "example": {"model": "shout", "input": "hi"},
    }],
}

PROBE_DEFAULTS = {"shape": "one word", "call": lambda m: m.shout("probe")}
'''

MODALITY_ROUTES = """\
from fastapi import APIRouter
from pydantic import BaseModel


class ShoutRequest(BaseModel):
    model: str | None = None
    input: str


def build_router(registry):
    router = APIRouter()

    @router.post("/v1/text/shout")
    def shout(req: ShoutRequest):
        model = registry.get_or_404("text/shout", req.model)
        return {"output": model.shout(req.input)}

    return router
"""


def _git(repo: Path, *args: str) -> str:
    result = _run_owned(
        ["git", "-c", "user.email=t@example.com", "-c", "user.name=t",
         "-c", "commit.gpgsign=false", "-C", str(repo), *args],
        timeout=60, capture_output=True,
    )
    return (result.stdout or "").strip()


def _write(repo: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def _commit(repo: Path, message: str) -> str:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


class _Repo(type(Path())):
    """The repository's path, plus the commit the fixture made."""

    first_commit: str


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A local repository serving github.com/acme/tools, with a branch and a tag."""
    root = tmp_path / "remote"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    _write(root, {
        "muse.yaml": HEADER,
        "echo_tools/__init__.py": "",
        "echo_tools/model.py": MODEL_PY,
        "shout/__init__.py": "",
        "shout/model.py": MODEL_PY,
        "mods/text_shout/__init__.py": MODALITY_INIT,
        "mods/text_shout/routes.py": MODALITY_ROUTES,
        "unrelated/big.txt": "not part of any package\n",
    })
    first = _commit(root, "one")
    _git(root, "tag", "v1")
    _git(root, "branch", "stable")
    monkeypatch.setattr(python_sources, "fetch_remote", lambda url: f"file://{root}")
    builtin_providers()
    out = _Repo(root)
    out.first_commit = first
    return out


def _fake_create_venv(target: Path) -> None:
    python = Path(target) / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("#!/bin/sh\n")
    python.chmod(0o755)
    site = python_sources._venv_site_packages(Path(target))
    site.mkdir(parents=True)


@pytest.fixture
def installer(monkeypatch):
    """Pull with a fake venv and pip; the git checkout is real."""
    discovery._reset_model_optional_paths_cache()
    packages._reset_cache_for_tests()
    _reset_known_models_cache()
    _reset_read_catalog_cache()
    with patch("muse.core.catalog_pull.create_venv", side_effect=_fake_create_venv) as create, \
         patch("muse.core.catalog_pull.install_into_venv") as pip, \
         patch("muse.core.catalog_pull.dedupe_after_install"), \
         patch("muse.core.catalog_pull._run_automatic_storage_maintenance"):
        yield create, pip
    discovery._reset_model_optional_paths_cache()
    packages._reset_cache_for_tests()
    _reset_known_models_cache()
    _reset_read_catalog_cache()


@pytest.fixture
def import_path(monkeypatch):
    """Apply a pulled model's venv `.pth` files to this interpreter."""
    def apply(model_id: str) -> None:
        site = python_sources._venv_site_packages(Path(_read_catalog()[model_id]["venv_path"]))
        for pth in sorted(site.glob("muse-source-*.pth")):
            monkeypatch.syspath_prepend(pth.read_text().strip())
    yield apply
    for name in [m for m in sys.modules if m.split(".")[0] in ("shout", "echo_tools")]:
        sys.modules.pop(name)


# ---------------------------------------------------------------- header


def test_header_parses_both_packages():
    header = parse_header(HEADER)
    assert header.package_ids() == ["echo-tools", "shout"]
    echo = header.select("echo-tools").model
    assert echo.weights is None
    assert echo.requirements == ("numpy",)
    assert echo.facts == {"description": "Echoes its input", "license": "MIT", "quality_tier": "good"}
    assert header.select("shout").modality.path == "mods/text_shout"


@pytest.mark.parametrize("mutate, message", [
    (lambda t: t + "extra: 1\n", "top level: unknown key(s) extra"),
    (lambda t: t.replace("      license: MIT\n", "      licence: MIT\n"),
     "package 'echo-tools'.model: unknown key(s) licence"),
    (lambda t: t.replace("      entry: shout.model:Model\n", ""),
     "package 'shout'.model: missing required key(s) entry"),
    (lambda t: t.replace("weights: none\n      description", "weights: hf://a/b@main\n      description"),
     "package 'echo-tools'.model.weights: must be 'none' or hf://owner/repo@<full 40-character commit>"),
    (lambda t: t.replace("{memory_gb: 0.1, device: cpu}\n  - id: shout", "{device: cpu}\n  - id: shout"),
     "package 'echo-tools'.model.capabilities.memory_gb"),
    (lambda t: t.replace("entry: echo_tools.model:Model", "entry: other.model:Model"),
     "must start with the package directory name 'echo_tools'"),
    (lambda t: t.replace("path: mods/text_shout", "path: ../text_shout"),
     "package 'shout'.modality.path"),
    (lambda t: t.replace("id: shout", "id: echo-tools"), "duplicate package id 'echo-tools'"),
    (lambda t: t.replace("quality_tier: good", "quality_tier: great"), "quality_tier: must be one of"),
    (lambda t: "packages: [", "not valid YAML"),
    (lambda t: "packages: []\n", "packages: must be a non-empty list"),
])
def test_header_validation_names_file_and_key(mutate, message):
    with pytest.raises(HeaderError) as excinfo:
        parse_header(mutate(HEADER))
    assert str(excinfo.value).startswith("muse.yaml: ")
    assert message in str(excinfo.value)


def test_package_selection():
    header = parse_header(HEADER)
    with pytest.raises(HeaderError, match="declares 2 packages; .*echo-tools, shout"):
        header.select(None)
    with pytest.raises(HeaderError, match="no package 'nope'; packages: echo-tools, shout"):
        header.select("nope")
    single = parse_header(HEADER.split("  - id: shout")[0])
    assert single.select(None).id == "echo-tools"


@pytest.mark.parametrize("uri", [
    "github://acme/tools/shout@v1", "github://acme", "github://acme/tools/a/b",
    "github://acme//shout", "github://acme/../shout",
])
def test_bad_uris_are_refused(uri):
    with pytest.raises(ResolverError):
        parse_github_uri(uri)


# ---------------------------------------------------------------- resolve


def test_provider_is_published():
    from muse.core.capabilities import _pull_line, server_block

    providers = {p["scheme"]: p for p in builtin_providers()}
    assert providers["github"]["options"] == ["revision"]
    server = server_block(version="0", node="n", base_url="http://x", providers=builtin_providers())
    assert "`github://` (`revision`)" in _pull_line(server)[0]


@pytest.mark.parametrize("revision", [None, "main", "stable", "v1", "first"])
def test_revision_resolves_to_a_commit(repo, revision):
    commit = repo.first_commit
    if revision == "first":
        revision = commit
    resolved = resolve("github://acme/tools/echo-tools", revision=revision)
    assert resolved.manifest["revision"] == commit
    assert resolved.manifest["package"]["commit"] == commit


def test_older_commit_and_unknown_revisions(repo):
    first = repo.first_commit
    _write(repo, {"echo_tools/model.py": MODEL_PY + "# two\n"})
    second = _commit(repo, "two")
    assert resolve("github://acme/tools/echo-tools").manifest["revision"] == second
    assert resolve("github://acme/tools/echo-tools", revision=first).manifest["revision"] == first
    for bad in ("nope", "0" * 40, first[:12]):
        with pytest.raises(RevisionError):
            resolve("github://acme/tools/echo-tools", revision=bad)


def test_branch_and_tag_with_one_name_is_refused(repo):
    _git(repo, "tag", "stable")
    with pytest.raises(RevisionError, match="both a branch and a tag"):
        resolve("github://acme/tools/echo-tools", revision="stable")


def test_unsupported_options_are_refused(repo):
    with pytest.raises(UnsupportedOptionError, match="--modality: a package declares"):
        resolve("github://acme/tools/echo-tools", modality="audio/process")
    with pytest.raises(UnsupportedOptionError, match="--base"):
        resolve("github://acme/tools/echo-tools", base_override="x")


def test_uri_without_package_needs_a_single_package(repo):
    with pytest.raises(ResolverError, match="echo-tools, shout"):
        resolve("github://acme/tools")
    _write(repo, {"muse.yaml": HEADER.split("  - id: shout")[0]})
    _commit(repo, "single")
    assert resolve("github://acme/tools").manifest["model_id"] == "echo-tools"


def test_resolve_reads_the_modality_without_running_it(repo):
    # A module-level side effect in routes.py would fire if resolve imported it.
    _write(repo, {"mods/text_shout/routes.py": "raise SystemExit('executed')\n" + MODALITY_ROUTES})
    commit = _commit(repo, "side effect")
    resolved = resolve("github://acme/tools/shout")
    package = resolved.manifest["package"]
    assert package == {
        "repo": "acme/tools", "commit": commit, "id": "shout",
        "model_path": "shout", "modality_path": "mods/text_shout", "modality": "text/shout",
    }
    assert resolved.manifest["backend_path"] == "shout.model:Model"
    assert resolved.manifest["weights"] == "none"
    assert resolved.artifact_provenance == ({
        "kind": "git", "repo": "github.com/acme/tools", "revision": commit,
        "paths": ["shout", "mods/text_shout"],
    },)
    assert any(
        "github.com/acme/tools at commit " + commit in n and "execute its code" in n
        for n in resolved.notices
    )


def test_resolve_rejects_a_modality_without_discovery(repo):
    _write(repo, {"mods/text_shout/__init__.py": "from .routes import build_router\nMODALITY = 'text/shout'\n"})
    _commit(repo, "no discovery")
    with pytest.raises(ResolverError, match="DISCOVERY"):
        resolve("github://acme/tools/shout")


def test_resolve_rejects_an_unknown_modality_without_package(repo):
    _write(repo, {"muse.yaml": HEADER.replace("modality: audio/process", "modality: audio/unknown")})
    _commit(repo, "unknown modality")
    with pytest.raises(ResolverError, match="'audio/unknown' is not installed"):
        resolve("github://acme/tools/echo-tools")


def test_hf_weights_are_pinned(repo):
    commit = "a" * 40
    _write(repo, {"muse.yaml": HEADER.replace(
        "weights: none\n      description", f"weights: hf://acme/echo-weights@{commit}\n      description")})
    _commit(repo, "weights")
    resolved = resolve("github://acme/tools/echo-tools")
    assert resolved.manifest["hf_repo"] == "acme/echo-weights"
    assert "weights" not in resolved.manifest
    assert resolved.artifact_provenance[1] == {
        "repo_id": "acme/echo-weights", "revision": commit, "subdir": "", "allow_patterns": None,
    }
    with patch("muse.core.resolvers_github.snapshot_download", return_value="/snap") as dl:
        assert resolved.download(Path("/cache")) == Path("/snap")
    dl.assert_called_once_with(repo_id="acme/echo-weights", revision=commit, cache_dir="/cache")


# ---------------------------------------------------------------- pull


def test_pull_model_in_existing_modality(repo, installer, import_path, caplog):
    create, pip = installer
    with caplog.at_level(logging.WARNING):
        assert pull("github://acme/tools/echo-tools") == "echo-tools"
    commit = repo.first_commit
    assert f"github.com/acme/tools at commit {commit}" in caplog.text
    row = _read_catalog()["echo-tools"]
    assert row["source"] == "github://acme/tools/echo-tools"
    assert row["revision"] == commit
    assert row["weights"] == "none"
    package = row["manifest"]["package"]
    assert len(package["files_sha256"]) == 64
    assert row["artifact_provenance"][0]["files_sha256"] == package["files_sha256"]
    assert Path(row["local_dir"]).name == "echo-tools"
    assert ["numpy"] in [c.args[1] for c in pip.call_args_list]
    checkout = Path(row["venv_path"]) / "muse-sources" / "pkg-echo-tools-model" / commit
    assert (checkout / "echo_tools" / "model.py").is_file()
    assert not (checkout / "unrelated").exists() and not (checkout / "shout").exists()

    entry = known_models()["echo-tools"]
    assert entry.modality == "audio/process"
    assert entry.backend_path == "echo_tools.model:Model"
    import_path("echo-tools")
    assert load_backend("echo-tools").shout("hi") == "HI!"


def test_pulled_modality_is_discovered_and_served(repo, installer, import_path):
    from fastapi.testclient import TestClient

    from muse.cli_impl.agent_routes import merge_openapi
    from muse.core.registry import ModalityRegistry
    from muse.core.server import create_app

    assert "text/shout" not in discovery.modality_tags()
    assert "text/shout" not in discovery.modality_discovery()
    pull("github://acme/tools/shout")
    assert "text/shout" in discovery.modality_tags()
    route = discovery.modality_discovery()["text/shout"]["routes"][0]
    assert route["path"] == "/v1/text/shout"
    assert ("text/shout", "POST", "/v1/text/shout") in discovery.modality_routes()
    assert "/v1/text/shout" in merge_openapi({"openapi": "3.1.0", "info": {}, "paths": {}})["paths"]
    # The running gateway's route table follows without a restart.
    from muse.cli_impl.gateway import _match_modality_route

    assert _match_modality_route("POST", "/v1/text/shout") == ("text/shout", {"POST"})
    # The post-pull probe finds the package modality's PROBE_DEFAULTS.
    from muse.cli_impl.probe_worker import _read_probe_defaults

    assert _read_probe_defaults("text/shout")["shape"] == "one word"

    import_path("shout")
    registry = ModalityRegistry()
    registry.register("text/shout", load_backend("shout"), manifest={"model_id": "shout"})
    routers = {
        tag: build(registry)
        for tag, build in discovery.discover_modalities(discovery.modality_dirs()).items()
    }
    client = TestClient(create_app(registry=registry, routers=routers))
    response = client.post("/v1/text/shout", json={"model": "shout", "input": "hey"})
    assert response.status_code == 200, response.text
    assert response.json() == {"output": "HEY!"}


def test_provenance_reports_the_code_commit(repo, installer):
    from muse.core.provenance import lookup_revision, revision_headers

    pull("github://acme/tools/echo-tools")
    rev = lookup_revision("echo-tools")
    assert rev.revision == repo.first_commit
    assert [(c.role, c.repo, c.revision) for c in rev.components] == [
        ("code", "github.com/acme/tools", repo.first_commit)]
    assert len(rev.artifacts_digest) == 16
    headers = dict(revision_headers(rev))
    assert headers[b"x-muse-model-revision"] == repo.first_commit.encode()


def test_changed_files_block_the_load(repo, installer):
    pull("github://acme/tools/shout")
    row = _read_catalog()["shout"]
    root = Path(row["venv_path"]) / "muse-sources" / "pkg-shout-modality" / repo.first_commit
    assert root / "mods" in [Path(p) for p in discovery.modality_dirs()]
    (root / "mods" / "text_shout" / "routes.py").write_text("print('tampered')\n")
    with pytest.raises(RuntimeError, match=r"files recorded at pull .*re-run `muse pull shout`"):
        load_backend("shout")
    packages._reset_cache_for_tests()
    assert "text/shout" not in discovery.modality_tags()


def test_bytecode_caches_do_not_change_the_hash(repo, installer):
    pull("github://acme/tools/echo-tools")
    row = _read_catalog()["echo-tools"]
    package = row["manifest"]["package"]
    cache = Path(row["venv_path"]) / "muse-sources" / "pkg-echo-tools-model" / repo.first_commit \
        / "echo_tools" / "__pycache__"
    cache.mkdir()
    (cache / "model.cpython-312.pyc").write_bytes(b"\0")
    assert packages.files_sha256(Path(row["venv_path"]), package) == package["files_sha256"]


def test_bundled_model_id_collision_is_refused_before_install(repo, installer):
    create, _pip = installer
    _write(repo, {"muse.yaml": HEADER.replace("model_id: echo-tools", "model_id: pixel-tools")})
    _commit(repo, "clash")
    with pytest.raises(ModelIdConflictError, match="bundled model script"):
        pull("github://acme/tools/echo-tools")
    create.assert_not_called()


def test_bundled_modality_collision_is_refused_before_install(repo, installer):
    create, _pip = installer
    _write(repo, {
        "muse.yaml": HEADER.replace("modality: text/shout", "modality: image/pixelart"),
        "mods/text_shout/__init__.py": MODALITY_INIT.replace("text/shout", "image/pixelart"),
    })
    _commit(repo, "modality clash")
    with pytest.raises(ModelIdConflictError, match="'image/pixelart', which muse already has"):
        pull("github://acme/tools/shout")
    create.assert_not_called()


def test_one_modality_from_two_commits_is_refused(repo, installer):
    pull("github://acme/tools/shout")
    _write(repo, {"mods/text_shout/routes.py": MODALITY_ROUTES + "# v2\n"})
    second = _commit(repo, "two")
    with pytest.raises(ModelIdConflictError, match="already provided by model 'shout'"):
        pull("github://acme/tools/shout", model_id="shout-2")
    # The same model may move to the new commit.
    assert pull("github://acme/tools/shout", revision=second) == "shout"
    assert _read_catalog()["shout"]["revision"] == second


def test_bare_id_repull_keeps_the_installed_commit(repo, installer):
    pull("github://acme/tools/echo-tools", revision="v1")
    _write(repo, {"echo_tools/model.py": MODEL_PY + "# two\n"})
    _commit(repo, "two")
    pull("echo-tools")
    assert _read_catalog()["echo-tools"]["revision"] == repo.first_commit


def test_remove_purge_drops_checkout_venv_and_modality(repo, installer):
    pull("github://acme/tools/shout")
    row = _read_catalog()["shout"]
    assert "text/shout" in discovery.modality_tags()
    remove("shout", purge=True)
    _reset_read_catalog_cache()
    assert "shout" not in _read_catalog()
    assert not Path(row["venv_path"]).exists()
    assert not Path(row["local_dir"]).exists()
    assert "text/shout" not in discovery.modality_tags()
    assert "text/shout" not in discovery.modality_discovery()


def test_modality_stays_while_another_model_brings_it(repo, installer):
    pull("github://acme/tools/shout")
    pull("github://acme/tools/shout", model_id="shout-copy")
    remove("shout", purge=True)
    _reset_read_catalog_cache()
    assert "text/shout" in discovery.modality_tags()
    remove("shout-copy", purge=True)
    _reset_read_catalog_cache()
    assert "text/shout" not in discovery.modality_tags()


def test_package_models_never_share_a_worker(repo, installer, monkeypatch):
    from muse.admin.operations import _colocation_group
    from muse.core import config

    monkeypatch.setattr(config, "get", lambda key, *a, **k: True if key == "server.colocate_workers" else None)
    pull("github://acme/tools/echo-tools")
    assert _colocation_group("echo-tools") is None



def test_running_gateway_publishes_a_pulled_modality(repo, installer, monkeypatch):
    """/openapi.json, /v1/capabilities and /llms.txt follow a pull without a restart."""
    import threading

    from fastapi.testclient import TestClient

    from muse.cli_impl import gateway as gw
    from muse.cli_impl.supervisor import SupervisorState

    monkeypatch.setenv("MUSE_ANONYMOUS_SCOPE", "discovery | inference")

    class Director:
        loaded: dict = {}
        lock = threading.RLock()

    state = SupervisorState(workers=[], device="cpu")
    state.director = Director()
    gw._reset_capabilities_cache()
    client = TestClient(gw.build_gateway(state=state))
    assert "/v1/text/shout" not in client.get("/openapi.json").json()["paths"]
    assert "text/shout" not in client.get("/v1/capabilities").text

    pull("github://acme/tools/shout")
    assert "/v1/text/shout" in client.get("/openapi.json").json()["paths"]
    capabilities = client.get("/v1/capabilities").json()
    assert "text/shout" in [m["modality"] for m in capabilities["modalities"]]
    assert "github" in [p["scheme"] for p in capabilities["server"]["pull"]["providers"]]
    llms = client.get("/llms.txt").text
    assert "text/shout" in llms and "`github://`" in llms, llms


# ---------------------------------------------------------------- hardening regressions


@pytest.mark.parametrize("bad_req", [
    "-r requirements.txt",
    "--target=/tmp/pwn",
    "--extra-index-url=https://evil.example/simple",
    " -e .",
    "./local-pkg",
    "pkg @ file:///tmp/evil",
    "pkg @ git+file:///tmp/evil",
    "pkg @ hg+file:///tmp/evil",
    "pkg @ bzr+file:///tmp/evil",
    "pkg @ svn+file:///tmp/evil",
    "pkg @ https://evil.example/pkg-1.0.whl",
    "pkg @ git+https://github.com/evil/repo.git",
    "numpy\n--target=/tmp/pwn",
])
def test_header_rejects_pip_flag_injection_and_invalid_requirements(bad_req):
    header = HEADER.replace('requirements: ["numpy"]', f"requirements: [{bad_req!r}]")
    with pytest.raises(HeaderError) as excinfo:
        parse_header(header)
    assert str(excinfo.value).startswith("muse.yaml: ")
    assert ".requirements" in str(excinfo.value)


def test_header_accepts_valid_pep508_requirements():
    header = HEADER.replace(
        'requirements: ["numpy"]',
        'requirements: ["numpy>=1.24", "imageio[ffmpeg]>=2.31.0; python_version >= \'3.10\'"]',
    )
    parsed = parse_header(header)
    assert parsed.select("echo-tools").model.requirements == (
        "numpy>=1.24",
        "imageio[ffmpeg]>=2.31.0; python_version >= '3.10'",
    )


def test_root_and_parent_stray_files_are_excluded_and_blocked(repo, installer):
    """install-1: --no-cone omits root/parent files (e.g. sitecustomize.py)
    and verify_installed rejects any stray file dropped outside the declared dir."""
    _write(repo, {
        "sitecustomize.py": "raise RuntimeError('root sitecustomize executed')\n",
        "mods/sitecustomize.py": "raise RuntimeError('parent sitecustomize executed')\n",
    })
    commit = _commit(repo, "add root and parent sitecustomize")
    pull("github://acme/tools/echo-tools")
    pull("github://acme/tools/shout")

    echo_row = _read_catalog()["echo-tools"]
    echo_co = Path(echo_row["venv_path"]) / "muse-sources" / "pkg-echo-tools-model" / commit
    assert not (echo_co / "sitecustomize.py").exists()
    assert not (echo_co / "muse.yaml").exists()
    assert (echo_co / "echo_tools" / "model.py").is_file()

    shout_row = _read_catalog()["shout"]
    shout_mod_co = Path(shout_row["venv_path"]) / "muse-sources" / "pkg-shout-modality" / commit
    assert not (shout_mod_co / "sitecustomize.py").exists()
    assert not (shout_mod_co / "mods" / "sitecustomize.py").exists()
    assert (shout_mod_co / "mods" / "text_shout" / "__init__.py").is_file()

    # Dropping a stray file outside the declared dir after pull must block load.
    (echo_co / "sitecustomize.py").write_text("pwned = True\n")
    with pytest.raises(RuntimeError, match="outside declared package directory"):
        load_backend("echo-tools")


@pytest.mark.parametrize("bytecode_rel", [
    "echo_tools/__pycache__/model.cpython-312.pyc",
    "echo_tools/model.pyc",
])
def test_committed_bytecode_is_rejected_at_checkout(repo, installer, bytecode_rel):
    """install-2: committed __pycache__ or *.pyc files fail checkout validation."""
    target = repo / bytecode_rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"\x00\x01\x02\x03")
    _commit(repo, "commit bytecode")
    with pytest.raises(RuntimeError, match="forbidden Python bytecode"):
        pull("github://acme/tools/echo-tools")


def test_package_venv_disables_bytecode_writing_in_subprocess(repo, installer):
    """install-2: installed source venv writes muse-no-bytecode.pth so worker
    subprocesses run with PYTHONDONTWRITEBYTECODE=1 and write no __pycache__."""
    import subprocess

    pull("github://acme/tools/echo-tools")
    row = _read_catalog()["echo-tools"]
    venv_path = Path(row["venv_path"])
    site = python_sources._venv_site_packages(venv_path)
    assert (site / python_sources._NO_BYTECODE_PTH_NAME).is_file()

    code = (
        f"import os, site, sys; site.addsitedir({str(site)!r}); "
        "import echo_tools.model; "
        "assert sys.dont_write_bytecode is True; "
        "assert os.environ.get('PYTHONDONTWRITEBYTECODE') == '1'; "
        "assert echo_tools.model.Model is not None"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
    checkout = venv_path / "muse-sources" / "pkg-echo-tools-model" / repo.first_commit
    assert not (checkout / "echo_tools" / "__pycache__").exists()


def test_repaired_modality_is_not_wedged_by_negative_cache(repo, installer):
    """#10-6: a verification failure must not permanently wedge the modality
    when the operator repairs/re-pulls the same commit (same venv_path +
    files_sha256) without restarting the server."""
    pull("github://acme/tools/shout")
    assert "text/shout" in discovery.modality_tags()

    # Corrupt the installed checkout and force a cache miss (e.g. cold server
    # or another catalog update seeing the corrupted files).
    row = _read_catalog()["shout"]
    expected_venv = row["venv_path"]
    expected_hash = row["manifest"]["package"]["files_sha256"]
    routes_file = (
        Path(expected_venv) / "muse-sources" / "pkg-shout-modality"
        / repo.first_commit / "mods" / "text_shout" / "routes.py"
    )
    routes_file.write_text("print('corrupted')\n")
    packages._reset_cache_for_tests()
    assert "text/shout" not in discovery.modality_tags()

    # Now repair by purging and re-pulling the exact same commit (same
    # venv_path and files_sha256), WITHOUT resetting packages' cache.
    remove("shout", purge=True)
    pull("github://acme/tools/shout")
    repaired = _read_catalog()["shout"]
    assert repaired["venv_path"] == expected_venv
    assert repaired["manifest"]["package"]["files_sha256"] == expected_hash
    assert "text/shout" in discovery.modality_tags()


def test_external_package_lazy_submodules_and_hf_plugin_write_no_bytecode(
    repo, installer, monkeypatch,
):
    """Blocker 5: importing an external package, its lazy submodules (inside
    build_router), and its hf.py in the host process writes zero __pycache__."""
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    _write(repo, {
        "mods/text_shout/lazy_helper.py": "VALUE = 'lazy-ok'\n",
        "mods/text_shout/routes.py": (
            "def build_router(registry):\n"
            "    from . import lazy_helper\n"
            "    return lazy_helper.VALUE\n"
        ),
        "mods/text_shout/hf.py": (
            "HF_PLUGIN = {\n"
            "    'modality': 'text/shout',\n"
            "    'runtime_path': 'x:Y',\n"
            "    'pip_extras': (),\n"
            "    'system_packages': (),\n"
            "    'priority': 100,\n"
            "    'sniff': lambda info: False,\n"
            "    'resolve': lambda *a, **kw: None,\n"
            "    'search': lambda *a, **kw: iter(()),\n"
            "}\n"
        ),
    })
    commit = _commit(repo, "lazy submodule and hf plugin")
    pull("github://acme/tools/shout")

    row = _read_catalog()["shout"]
    mod_co = Path(row["venv_path"]) / "muse-sources" / "pkg-shout-modality" / commit
    mod_dir = mod_co / "mods" / "text_shout"

    mod = discovery._load_package(mod_dir)
    assert mod.build_router(None) == "lazy-ok"
    plugins = discovery.discover_hf_plugins([mod_co / "mods"])
    assert [p["modality"] for p in plugins] == ["text/shout"]

    assert list(mod_co.rglob("__pycache__")) == []
    assert list(mod_co.rglob("*.pyc")) == []
    # Re-pull must also succeed cleanly since zero bytecode was written.
    pull("github://acme/tools/shout")


def test_repull_cleans_untracked_pycache_in_existing_checkout_but_rejects_symlink(
    repo, installer,
):
    """Blocker 5: re-pull/refresh does not wedge on leftover untracked
    __pycache__ in an existing checkout, while still rejecting symlinks."""
    pull("github://acme/tools/shout")
    row = _read_catalog()["shout"]
    mod_co = (
        Path(row["venv_path"]) / "muse-sources" / "pkg-shout-modality" / repo.first_commit
    )
    stale_cache = mod_co / "mods" / "text_shout" / "__pycache__"
    stale_cache.mkdir()
    (stale_cache / "routes.cpython-312.pyc").write_bytes(b"\x00\x01\x02\x03")

    # Re-pulling the same package/commit cleans untracked __pycache__ and succeeds.
    pull("github://acme/tools/shout")
    assert not stale_cache.exists()

    # A symlinked __pycache__ must STILL be rejected.
    target_dir = repo / "outside_cache"
    target_dir.mkdir()
    stale_cache.symlink_to(target_dir)
    with pytest.raises(RuntimeError, match="local changes|forbidden Python bytecode"):
        pull("github://acme/tools/shout")


def test_installed_modality_roots_re_verifies_on_catalog_modality_path_change(
    repo, installer,
):
    import json

    from muse.core import catalog_store

    pull("github://acme/tools/shout")
    assert len(packages.installed_modality_roots()) == 1

    # Mutate catalog.json modality_path while keeping venv_path and files_sha256 unchanged.
    cat_path = catalog_store._catalog_path()
    data = json.loads(cat_path.read_text(encoding="utf-8"))
    data["shout"]["manifest"]["package"]["modality_path"] = "mods/other_path"
    cat_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    # Without resetting _verified, the expanded cache key must force re-verification
    # and reject the mismatched modality_path.
    assert packages.installed_modality_roots() == ()
