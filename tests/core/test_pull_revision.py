"""Pull revisions and the provider contract.

Covers: the contract in `muse.core.resolvers` (options, revisions, immutable
identity), the HF and file providers against it, reviewed pins (plugin and
curated), `--revision` threading through `catalog_pull.pull`, re-pull
behaviour, and the published provider facts.
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from muse.core import resolvers as R
from muse.core.resolvers import (
    Resolver,
    ResolvedModel,
    ResolverError,
    RevisionError,
    UnsupportedOptionError,
)

COMMIT_A = "a" * 40
COMMIT_B = "b" * 40
DECIMA = "amyrmahdy/decima-base"
DECIMA_PIN = "e5d84ab3a8436cedc45b0daefa91979f68319455"
DECIMA_MAIN = "c0f3e31be4bce508d60c929b03d22094564aa3fe"


@pytest.fixture
def clean_registry():
    saved = dict(R._RESOLVERS)
    R._reset_registry_for_tests()
    yield
    R._RESOLVERS.clear()
    R._RESOLVERS.update(saved)


def _resolved(revision=COMMIT_A, provenance=(), model_id="m"):
    manifest = {"model_id": model_id, "modality": "x/y", "hf_repo": "o/r"}
    if revision is not None:
        manifest["revision"] = revision
    return ResolvedModel(
        manifest=manifest, backend_path="a.b:C",
        download=lambda cache: cache, artifact_provenance=provenance,
    )


# --- contract ---------------------------------------------------------------


class _Recording(Resolver):
    scheme = "rec"
    options = frozenset({"revision"})
    unsupported_reasons = {"base_override": "no adapters here"}

    def __init__(self, result=None):
        self.calls = []
        self.result = result or _resolved()

    def resolve(self, uri, **options):
        self.calls.append(options)
        return self.result

    def search(self, query, **filters):
        return []


def test_unsupported_option_is_refused_with_its_reason(clean_registry):
    r = _Recording()
    R.register_resolver(r)
    with pytest.raises(UnsupportedOptionError, match="rec:// does not accept --base: no adapters here"):
        R.resolve("rec://x", base_override="sdxl")
    with pytest.raises(UnsupportedOptionError, match="--modality"):
        R.resolve("rec://x", modality="x/y")
    assert r.calls == []


def test_only_set_options_are_forwarded(clean_registry):
    r = _Recording()
    R.register_resolver(r)
    R.resolve("rec://x")
    R.resolve("rec://x", revision="v1.0")
    assert r.calls == [{}, {"revision": "v1.0"}]


def test_options_must_be_shared_option_names():
    with pytest.raises(TypeError, match="unknown option"):
        class _Bad(Resolver):  # noqa: F841
            scheme = "bad"
            options = frozenset({"colour"})


@pytest.mark.parametrize("rev", ["", " ", "a b", "-x", "x\n", "r" * 256, 3])
def test_malformed_revision_is_refused(clean_registry, rev):
    R.register_resolver(_Recording())
    with pytest.raises(RevisionError):
        R.resolve("rec://x", revision=rev)


def test_resolve_must_return_an_immutable_identity(clean_registry):
    R.register_resolver(_Recording(_resolved(revision="main")))
    with pytest.raises(ResolverError, match="no immutable identity"):
        R.resolve("rec://x")


def test_content_hashes_are_an_immutable_identity(clean_registry):
    hashed = _resolved(revision=None, provenance=({"sha256": "f" * 64},))
    R.register_resolver(_Recording(hashed))
    assert R.resolve("rec://x") is hashed


def test_describe_lists_cli_option_names():
    from muse.core.resolvers_file import FileResolver
    from muse.core.resolvers_hf import HFResolver

    assert HFResolver(plugins=[]).describe() == {
        "scheme": "hf", "options": ["modality", "revision", "base"],
    }
    assert FileResolver().describe() == {"scheme": "file", "options": ["modality"]}


def test_builtin_providers_describes_both():
    schemes = [p["scheme"] for p in R.builtin_providers()]
    assert {"hf", "file"} <= set(schemes)


# --- HF provider ------------------------------------------------------------


def _plain_plugin(modality="audio/speech"):
    def _resolve(repo_id, variant, info):
        return ResolvedModel(
            manifest={"model_id": "m", "modality": modality, "hf_repo": repo_id,
                      "revision": info.sha},
            backend_path="a.b:C", download=lambda cache: cache,
        )
    return {"modality": modality, "sniff": lambda info: True, "resolve": _resolve}


def _hf(plugins, repo_info):
    from muse.core.resolvers_hf import HFResolver

    resolver = HFResolver(plugins=plugins)
    resolver._api = MagicMock()
    resolver._api.repo_info.side_effect = repo_info
    return resolver


def test_hf_tag_or_branch_resolves_to_its_commit():
    seen = []

    def repo_info(repo_id, revision=None):
        seen.append(revision)
        return SimpleNamespace(id=repo_id, sha=COMMIT_B, siblings=[], tags=[])

    out = _hf([_plain_plugin()], repo_info).resolve("hf://o/r", revision="v1.0")
    assert seen == ["v1.0"]
    assert out.manifest["revision"] == COMMIT_B


def test_hf_full_commit_must_come_back_unchanged():
    def repo_info(repo_id, revision=None):
        return SimpleNamespace(id=repo_id, sha=COMMIT_B, siblings=[], tags=[])

    with pytest.raises(ResolverError, match="unexpected commit"):
        _hf([_plain_plugin()], repo_info).resolve("hf://o/r", revision=COMMIT_A)


def test_hf_unknown_revision_is_a_revision_error_without_retry():
    from huggingface_hub.utils import RevisionNotFoundError

    calls = []

    def repo_info(repo_id, revision=None):
        calls.append(revision)
        raise RevisionNotFoundError("nope", response=MagicMock())

    with pytest.raises(RevisionError, match="has no revision 'nope-tag'"):
        _hf([_plain_plugin()], repo_info).resolve("hf://o/r", revision="nope-tag")
    assert calls == ["nope-tag"]


def _decima_hub():
    """Fake Hub where main has moved past the reviewed commit."""
    from tests.modalities.decision_evaluation.test_hf import decima_info

    calls = []

    def repo_info(repo_id, revision=None):
        calls.append(revision)
        if revision in (None, "main"):
            return decima_info(sha=DECIMA_MAIN)
        if revision in (DECIMA_PIN, "v-reviewed"):
            return decima_info(sha=DECIMA_PIN)
        raise AssertionError(revision)

    return repo_info, calls


def _decision_plugin():
    from muse.modalities.decision_evaluation.hf import HF_PLUGIN

    return HF_PLUGIN


def test_decima_resolves_at_its_pin_after_main_moved():
    repo_info, calls = _decima_hub()
    out = _hf([_decision_plugin(), _plain_plugin()], repo_info).resolve(f"hf://{DECIMA}")
    assert calls == [DECIMA_PIN]
    assert out.manifest["revision"] == DECIMA_PIN
    assert out.manifest["model_id"] == "decima-base"


def test_decima_revision_resolving_to_the_pin_is_accepted():
    repo_info, _ = _decima_hub()
    out = _hf([_decision_plugin()], repo_info).resolve(
        f"hf://{DECIMA}", revision="v-reviewed",
    )
    assert out.manifest["revision"] == DECIMA_PIN


def test_decima_revision_elsewhere_names_both_commits():
    repo_info, _ = _decima_hub()
    with pytest.raises(RevisionError) as exc:
        _hf([_decision_plugin()], repo_info).resolve(f"hf://{DECIMA}", revision="main")
    assert DECIMA_MAIN in str(exc.value) and DECIMA_PIN in str(exc.value)


def test_hf_plugin_pin_must_be_a_commit():
    plugin = dict(_plain_plugin(), pinned_revision=lambda repo: "main")
    with pytest.raises(ResolverError, match="not a 40-character commit"):
        _hf([plugin], lambda *a, **k: None).resolve("hf://o/r")


# --- file provider ------------------------------------------------------------


def test_file_provider_refuses_revision_and_says_why(clean_registry):
    from muse.core.resolvers_file import FileResolver

    R.register_resolver(FileResolver())
    with pytest.raises(UnsupportedOptionError, match="SHA-256"):
        R.resolve("file:///tmp/x.gguf", revision="main")
    with pytest.raises(UnsupportedOptionError, match="SHA-256"):
        FileResolver().resolve("file:///tmp/x.gguf", revision="main")
    with pytest.raises(UnsupportedOptionError, match="LoRA"):
        R.resolve("file:///tmp/x.gguf", base_override="b")


# --- catalog pull -----------------------------------------------------------


class _CatalogFake(Resolver):
    scheme = "hf"
    options = frozenset({"modality", "revision", "base_override"})

    def __init__(self, commits):
        self.commits = commits  # revision (or None) -> commit
        self.calls = []
        self.downloads = 0

    def resolve(self, uri, **options):
        self.calls.append(options)
        commit = self.commits[options.get("revision")]
        repo = uri.split("://", 1)[1].split("@")[0]

        def _download(cache):
            self.downloads += 1
            return cache / "w"

        return ResolvedModel(
            manifest={"model_id": repo.split("/")[-1].lower(), "modality": "x/y",
                      "hf_repo": repo, "revision": commit, "pip_extras": []},
            backend_path="a.b:C", download=_download,
        )

    def search(self, query, **filters):
        return []


@pytest.fixture
def catalog(tmp_path, monkeypatch, clean_registry):
    from muse.core.catalog import _reset_known_models_cache
    from muse.core.catalog_store import _reset_read_catalog_cache

    monkeypatch.setenv("MUSE_CATALOG_DIR", str(tmp_path))
    _reset_known_models_cache()
    _reset_read_catalog_cache()
    with patch("muse.core.catalog_pull.create_venv"), \
         patch("muse.core.catalog_pull.ensure_venv"), \
         patch("muse.core.catalog_pull.install_into_venv"), \
         patch("muse.core.catalog_pull.install_python_sources"), \
         patch("muse.core.catalog_pull.validate_snapshot_code"), \
         patch("muse.core.catalog_pull.dedupe_after_install"), \
         patch("muse.core.catalog_pull._run_automatic_storage_maintenance"), \
         patch("muse.core.catalog_pull.seed_repo", return_value=()), \
         patch("muse.core.weights_dedupe.dedupe_weights_after_pull"):
        yield tmp_path
    _reset_known_models_cache()
    _reset_read_catalog_cache()


def _installed(model_id):
    from muse.core.catalog import _read_catalog

    return _read_catalog()[model_id]["revision"]


def test_pull_threads_revision_and_records_the_commit(catalog):
    from muse.core.catalog import pull

    fake = _CatalogFake({None: COMMIT_A, "v2": COMMIT_B})
    R.register_resolver(fake)
    assert pull("hf://org/Thing", revision="v2") == "thing"
    assert fake.calls[-1] == {"revision": "v2"}
    assert _installed("thing") == COMMIT_B


def test_bare_id_repull_keeps_the_installed_commit_unless_revision_given(catalog):
    from muse.core.catalog import pull

    fake = _CatalogFake({None: COMMIT_A, COMMIT_A: COMMIT_A, "main": COMMIT_B})
    R.register_resolver(fake)
    pull("hf://org/Thing")
    assert _installed("thing") == COMMIT_A
    pull("thing")  # re-pull: pinned to what is installed
    assert fake.calls[-1]["revision"] == COMMIT_A
    assert _installed("thing") == COMMIT_A
    pull("thing", revision="main")  # explicit move
    assert fake.calls[-1]["revision"] == "main"
    assert _installed("thing") == COMMIT_B


def test_uri_repull_moves_to_the_default_branch(catalog):
    from muse.core.catalog import pull

    fake = _CatalogFake({None: COMMIT_A})
    R.register_resolver(fake)
    pull("hf://org/Thing")
    fake.commits[None] = COMMIT_B
    pull("hf://org/Thing")
    assert _installed("thing") == COMMIT_B


def _curated(revision=COMMIT_A, uri="hf://org/Thing", capabilities=None):
    from muse.core.curated import CuratedEntry

    return CuratedEntry(
        id="thing-cur", bundled=False, uri=uri, modality="x/y", size_gb=None,
        description=None, tags=(), revision=revision,
        capabilities=dict(capabilities or {}),
    )


# An entry that enables remote code: its pin is the reviewed code, so a
# --revision elsewhere is refused.
_REVIEWED = {"trust_remote_code": True}


def test_curated_pin_conflict_with_a_full_commit_fails_before_resolving(catalog):
    from muse.core.catalog import pull

    fake = _CatalogFake({})
    R.register_resolver(fake)
    with patch("muse.core.catalog_pull.find_curated",
               return_value=_curated(capabilities=_REVIEWED)):
        with pytest.raises(RevisionError) as exc:
            pull("thing-cur", revision=COMMIT_B)
    assert COMMIT_A in str(exc.value) and COMMIT_B in str(exc.value)
    assert fake.calls == []


def test_curated_pin_conflict_with_a_tag_fails_before_download(catalog):
    from muse.core.catalog import pull

    fake = _CatalogFake({"main": COMMIT_B})
    R.register_resolver(fake)
    with patch("muse.core.catalog_pull.find_curated",
               return_value=_curated(capabilities=_REVIEWED)):
        with pytest.raises(RevisionError) as exc:
            pull("thing-cur", revision="main")
    assert "main (commit " + COMMIT_B in str(exc.value) and COMMIT_A in str(exc.value)
    assert fake.downloads == 0


def test_curated_pin_is_fetched_without_revision(catalog):
    from muse.core.catalog import pull

    fake = _CatalogFake({COMMIT_A: COMMIT_A})
    R.register_resolver(fake)
    with patch("muse.core.catalog_pull.find_curated", return_value=_curated()):
        assert pull("thing-cur") == "thing-cur"
    assert fake.calls[-1]["revision"] == COMMIT_A
    assert _installed("thing-cur") == COMMIT_A


def test_curated_pin_is_installed_after_the_default_branch_moved(catalog):
    """A shipped curated id installs its pin, not the moved default branch."""
    from muse.core.catalog import pull
    from muse.core.curated import find_curated

    entry = find_curated("all-minilm-l6-v2")
    assert entry is not None and entry.revision
    moved = "c" * 40
    assert moved != entry.revision
    fake = _CatalogFake({None: moved, "main": moved, entry.revision: entry.revision})
    R.register_resolver(fake)
    assert pull("all-minilm-l6-v2") == "all-minilm-l6-v2"
    assert fake.calls[-1]["revision"] == entry.revision
    assert _installed("all-minilm-l6-v2") == entry.revision
    pull("all-minilm-l6-v2")  # a re-pull stays on the pin
    assert _installed("all-minilm-l6-v2") == entry.revision


def test_revision_main_follows_the_branch_for_a_plain_curated_entry(catalog):
    """Following a branch is the caller's per-pull choice."""
    from muse.core.catalog import pull

    fake = _CatalogFake({COMMIT_A: COMMIT_A, "main": COMMIT_B})
    R.register_resolver(fake)
    with patch("muse.core.catalog_pull.find_curated", return_value=_curated()):
        pull("thing-cur", revision="main")
        assert fake.calls[-1]["revision"] == "main"
        assert _installed("thing-cur") == COMMIT_B
        pull("thing-cur")  # without --revision it goes back to the pin
        assert _installed("thing-cur") == COMMIT_A


def test_revision_on_a_bundled_model_is_refused(catalog):
    from muse.core.catalog import known_models, pull
    from muse.core.catalog_pull import PullOptionError
    from muse.core.curated import find_curated

    bundled = next(m for m in known_models() if find_curated(m) is None)
    with pytest.raises(PullOptionError, match="bundled model script"):
        pull(bundled, revision="main")


def test_revision_on_file_uri_is_refused_before_work(catalog):
    from muse.core.catalog import pull
    from muse.core.resolvers_file import FileResolver

    R.register_resolver(FileResolver())
    with pytest.raises(UnsupportedOptionError, match="SHA-256"):
        pull("file:///tmp/x.gguf", revision="main")


# --- CLI ------------------------------------------------------------------


def test_cli_reports_an_update_between_commits(catalog, capsys):
    from muse.cli_impl.pull_cmd import run_pull

    fake = _CatalogFake({None: COMMIT_A, COMMIT_A: COMMIT_A, "main": COMMIT_B})
    R.register_resolver(fake)
    assert run_pull("hf://org/Thing", no_probe=True, verbose=False, base=None,
                    model_id=None) == 0
    assert f"thing installed at revision {COMMIT_A}" in capsys.readouterr().out
    assert run_pull("thing", no_probe=True, verbose=False, base=None,
                    model_id=None) == 0
    assert f"thing stays at revision {COMMIT_A}" in capsys.readouterr().out
    assert run_pull("thing", no_probe=True, verbose=False, base=None,
                    model_id=None, revision="main") == 0
    assert (f"thing updated from revision {COMMIT_A} to {COMMIT_B}"
            in capsys.readouterr().out)


@pytest.mark.parametrize("identifier, revision, needle", [
    ("file:///tmp/x.gguf", "main", "SHA-256"),
    ("hf://org/Thing", "a b", "revision must be"),
])
def test_cli_revision_errors_exit_2(catalog, capsys, identifier, revision, needle):
    from muse.cli_impl.pull_cmd import run_pull
    from muse.core.resolvers_file import FileResolver

    R.register_resolver(FileResolver())
    R.register_resolver(_CatalogFake({}))

    rc = run_pull(identifier, no_probe=True, verbose=False, base=None,
                  model_id=None, revision=revision)
    assert rc == 2
    assert needle in capsys.readouterr().err


def test_cli_unknown_revision_exits_2(catalog, capsys):
    from muse.cli_impl.pull_cmd import run_pull

    class _Unknown(_CatalogFake):
        def resolve(self, uri, **options):
            raise RevisionError("'org/Thing' has no revision 'nope'")

    R.register_resolver(_Unknown({}))
    rc = run_pull("hf://org/Thing", no_probe=True, verbose=False, base=None,
                  model_id=None, revision="nope")
    assert rc == 2
    assert "has no revision 'nope'" in capsys.readouterr().err


# --- published facts --------------------------------------------------------


def test_capabilities_and_llms_txt_name_the_providers():
    from muse.core.capabilities import build_document, render_llms_txt, server_block

    providers = [{"scheme": "file", "options": ["modality"]},
                 {"scheme": "hf", "options": ["modality", "revision", "base"]}]
    server = server_block(version="1.2.3", node="n", base_url="http://n:8000",
                          providers=providers)
    assert server["pull"] == {"providers": providers, "common_options": ["id", "no_probe"]}
    doc = build_document(server=server, discovery={}, models=[])
    text = render_llms_txt(doc)
    lines = [ln for ln in text.splitlines() if "Pull providers" in ln]
    assert len(lines) == 1
    assert "`hf://` (`modality`, `revision`, `base`)" in lines[0]
    assert "`file://` (`modality`)" in lines[0]
    assert "server" in doc and "pull" not in server_block(
        version="1", node="n", base_url="http://n:8000",
    )


def test_models_list_json_includes_the_installed_revision(monkeypatch):
    from muse.cli_impl import models_list as ml

    entry = SimpleNamespace(modality="x/y", description="d", extra={})
    monkeypatch.setattr(ml, "_load_known_models", lambda: {"m": entry, "n": entry})
    monkeypatch.setattr(ml, "_load_curated_entries", lambda: {})
    monkeypatch.setattr(ml, "_read_catalog_data",
                        lambda: {"m": {"revision": COMMIT_A, "enabled": True}})
    monkeypatch.setattr(ml, "_is_pulled_for_row", lambda mid: mid == "m")
    monkeypatch.setattr(ml, "_is_enabled_for_row", lambda mid: True)
    monkeypatch.setattr(ml, "_director_loaded_ids", lambda: set())
    monkeypatch.setattr(ml, "_host_auto_cuda_once", lambda: (lambda: False))
    rows = {r.id: r.as_json() for r in ml.build_rows()}
    assert rows["m"]["revision"] == COMMIT_A
    assert rows["n"]["revision"] is None


def test_admin_route_validates_revision(tmp_path, monkeypatch):
    from muse.admin.routes.models import _pull_options

    monkeypatch.setenv("MUSE_CATALOG_DIR", str(tmp_path))
    assert _pull_options({"revision": "v1"}, "hf://o/r") == {"revision": "v1"}
    for body, ident in (({"revision": "main"}, "file:///tmp/x.gguf"),
                        ({"revision": "a b"}, "hf://o/r"),
                        ({"revision": ""}, "hf://o/r")):
        out = _pull_options(body, ident)
        assert not isinstance(out, dict) and out.status_code == 400


def test_admin_job_passes_revision_to_the_cli(tmp_path):
    from muse.admin.jobs import JobStore
    from muse.admin.operations import pull_model

    store = JobStore()
    job = store.create("pull", "hf://o/r")
    with patch("muse.admin.operations._run_subprocess_into_job") as run:
        pull_model("hf://o/r", store=store, job=job, revision="v1")
    cmd = run.call_args.args[0]
    assert "--revision=v1" in cmd and cmd[-2:] == ["--", "hf://o/r"]


def test_admin_client_and_mcp_send_revision():
    from muse.admin.client import AdminClient
    from muse.mcp.tools.admin import ADMIN_TOOLS

    client = AdminClient.__new__(AdminClient)
    client._request = MagicMock(return_value={})
    client.pull("hf://o/r", revision="v1")
    assert client._request.call_args.kwargs["json"] == {
        "identifier": "hf://o/r", "revision": "v1",
    }
    entry = next(t for t in ADMIN_TOOLS if t.tool.name == "muse_pull_model")
    assert "revision" in entry.tool.inputSchema["properties"]
    mcp_client = SimpleNamespace(admin=MagicMock())
    mcp_client.admin.pull.return_value = {"job_id": "j", "status": "pending"}
    entry.handler(mcp_client, {"identifier": "hf://o/r", "revision": "v1"})
    assert mcp_client.admin.pull.call_args.kwargs["revision"] == "v1"


def test_models_info_shows_the_revision(monkeypatch):
    from muse.cli_impl.models_info_display import format_info
    from muse.core.catalog import CatalogEntry

    monkeypatch.setattr("muse.cli_impl.supervisor._host_auto_uses_cuda", lambda: False)
    entry = CatalogEntry(
        model_id="m", modality="audio/speech", backend_path="a.b:C",
        hf_repo="o/r", description="d", pip_extras=(), system_packages=(), extra={},
    )
    out = format_info("m", catalog_known={"m": entry},
                      catalog_data={"enabled": True, "revision": COMMIT_A})
    assert f"revision:        {COMMIT_A}" in out
