"""Tests for the `muse models set-gpu-layers` CLI verb (spec 2026-07-08).

Mirrors test_set_device_cli.py: the verb writes a per-model
`gpu_layers_override` into the catalog; load_backend honors it on the
next cold load. GGUF-only: models without capabilities.gguf_file are
refused (honest error beats a silently ignored pin).

click has no negative-number heuristic for positional arguments, so a
bare `-1` (all layers on GPU -- the verb's primary documented value) dies
at the shell with "Error: No such option: -1" before any Python code
here runs; `--all` is the shell-safe spelling. The command is a client of
POST /v1/admin/models/{id}/gpu-layers, served by the `admin_server` fixture.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest


@pytest.fixture
def tmp_catalog(tmp_path, monkeypatch, admin_server):
    monkeypatch.setenv("MUSE_CATALOG_DIR", str(tmp_path))
    from muse.core.catalog import _reset_known_models_cache
    _reset_known_models_cache()
    yield tmp_path
    _reset_known_models_cache()


def _seed_gguf(tmp_path, model_id="test-gguf", capabilities=None):
    from muse.core.catalog import _reset_known_models_cache
    entry = {
        "pulled_at": "...", "hf_repo": "org/repo", "local_dir": "/w",
        "venv_path": "/v", "python_path": "/v/bin/python",
        "enabled": True, "source": "hf://org/repo",
        "manifest": {
            "model_id": model_id, "modality": "chat/completion",
            "hf_repo": "org/repo",
            "backend_path": "muse.modalities.chat_completion.runtimes.llama_server:LlamaServerModel",
            "capabilities": capabilities if capabilities is not None
                            else {"gguf_file": "m.gguf"},
        },
    }
    (tmp_path / "catalog.json").write_text(json.dumps({model_id: entry}))
    _reset_known_models_cache()


def _set(*args: str) -> int:
    from muse.cli import main

    return main(["models", "set-gpu-layers", "test-gguf", *args])


def test_set_writes_override(tmp_catalog):
    from muse.core.catalog import _read_catalog
    _seed_gguf(tmp_catalog)
    assert _set("30") == 0
    assert _read_catalog()["test-gguf"]["gpu_layers_override"] == 30


def test_clear_removes_override(tmp_catalog):
    from muse.core.catalog import _read_catalog
    _seed_gguf(tmp_catalog)
    assert _set("30") == 0
    assert _set("--clear") == 0
    assert "gpu_layers_override" not in _read_catalog()["test-gguf"]


def test_zero_positional_accepted(tmp_catalog):
    """0 (pure CPU) is a normal positional value."""
    from muse.core.catalog import _read_catalog
    _seed_gguf(tmp_catalog)
    assert _set("0") == 0
    assert _read_catalog()["test-gguf"]["gpu_layers_override"] == 0


def test_all_flag_writes_minus_one(tmp_catalog):
    """--all is the shell-safe way to request -1 (all layers on GPU)."""
    from muse.core.catalog import _read_catalog
    _seed_gguf(tmp_catalog)
    assert _set("--all") == 0
    assert _read_catalog()["test-gguf"]["gpu_layers_override"] == -1


def test_negative_one_after_double_dash_is_accepted(tmp_catalog):
    """`--` ends option parsing, so -1 reaches the API, which allows it."""
    from muse.core.catalog import _read_catalog
    _seed_gguf(tmp_catalog)
    assert _set("--", "-1") == 0
    assert _read_catalog()["test-gguf"]["gpu_layers_override"] == -1


def test_below_minus_one_exits_2(tmp_catalog):
    _seed_gguf(tmp_catalog)
    assert _set("--", "-2") == 2


@pytest.mark.parametrize("args", [(), ("30", "--all"), ("30", "--clear"), ("--all", "--clear")])
def test_not_exactly_one_target_exits_2(tmp_catalog, args, capsys):
    """Exactly one of a layer count, --all or --clear."""
    from muse.core.catalog import _read_catalog
    _seed_gguf(tmp_catalog)
    assert _set(*args) == 2
    assert "exactly one" in capsys.readouterr().err
    assert "gpu_layers_override" not in _read_catalog()["test-gguf"]


def test_unknown_model_error_names_not_pulled_not_gguf(tmp_catalog, capsys):
    """An unknown/never-pulled model given N gets the uniform 'not pulled'
    error, not the misleading 'is not a GGUF model' refusal."""
    from muse.cli import main
    assert main(["models", "set-gpu-layers", "never-pulled", "10"]) == 2
    err = capsys.readouterr().err
    assert "never-pulled" in err
    assert "not pulled" in err
    assert "GGUF" not in err


def test_non_gguf_model_refused(tmp_catalog):
    """A model without capabilities.gguf_file is refused: the pin would be
    silently ignored by non-llama.cpp runtimes."""
    from muse.core.catalog import _read_catalog
    _seed_gguf(tmp_catalog, capabilities={})  # no gguf_file
    assert _set("30") == 2
    assert "gpu_layers_override" not in _read_catalog()["test-gguf"]


def test_clear_on_non_gguf_still_allowed(tmp_catalog):
    """--clear works even on a non-GGUF entry (an operator removing a
    stale pin after a manifest change)."""
    _seed_gguf(tmp_catalog, capabilities={})
    assert _set("--clear") == 0


def test_info_reports_pin(tmp_catalog, capsys):
    from muse.cli import main
    _seed_gguf(tmp_catalog)
    assert _set("30") == 0
    capsys.readouterr()
    assert main(["models", "info", "test-gguf"]) == 0
    assert "gpu_layers_override: 30" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Subprocess tests: exercise the REAL click/typer argument parser.
#
# Only a real `python -m muse.cli ...` invocation exercises the shipped
# entry point end to end: "bare -1 dies at the shell", and --all fixes it.
# ---------------------------------------------------------------------------

def _run_cli(tmp_path, *args, timeout=30):
    env = dict(os.environ)
    env["MUSE_CATALOG_DIR"] = str(tmp_path)
    return subprocess.run(
        [sys.executable, "-m", "muse.cli", "models", "set-gpu-layers", *args],
        capture_output=True, text=True, timeout=timeout, env=env,
    )


def test_subprocess_positional_n_writes_override(tmp_catalog):
    from muse.core.catalog import _read_catalog
    _seed_gguf(tmp_catalog)
    r = _run_cli(tmp_catalog, "test-gguf", "30")
    assert r.returncode == 0, f"stdout={r.stdout!r} stderr={r.stderr!r}"
    assert _read_catalog()["test-gguf"]["gpu_layers_override"] == 30


def test_subprocess_all_flag_writes_minus_one(tmp_catalog):
    """FINDING 1 regression test: `muse models set-gpu-layers <id> --all`
    must succeed at the real shell. A bare `-1` positional cannot (click
    has no negative-number heuristic and dies with "No such option: -1"
    before any muse code runs) -- --all is the shell-safe replacement."""
    from muse.core.catalog import _read_catalog
    _seed_gguf(tmp_catalog)
    r = _run_cli(tmp_catalog, "test-gguf", "--all")
    assert r.returncode == 0, f"stdout={r.stdout!r} stderr={r.stderr!r}"
    assert _read_catalog()["test-gguf"]["gpu_layers_override"] == -1


def test_subprocess_clear_removes_override(tmp_catalog):
    from muse.core.catalog import _read_catalog
    _seed_gguf(tmp_catalog)
    r1 = _run_cli(tmp_catalog, "test-gguf", "30")
    assert r1.returncode == 0, f"stdout={r1.stdout!r} stderr={r1.stderr!r}"
    r2 = _run_cli(tmp_catalog, "test-gguf", "--clear")
    assert r2.returncode == 0, f"stdout={r2.stdout!r} stderr={r2.stderr!r}"
    assert "gpu_layers_override" not in _read_catalog()["test-gguf"]


def test_subprocess_n_and_all_together_exits_2(tmp_catalog):
    _seed_gguf(tmp_catalog)
    r = _run_cli(tmp_catalog, "test-gguf", "30", "--all")
    assert r.returncode == 2, f"stdout={r.stdout!r} stderr={r.stderr!r}"


def test_subprocess_neither_n_nor_flag_exits_2(tmp_catalog):
    _seed_gguf(tmp_catalog)
    r = _run_cli(tmp_catalog, "test-gguf")
    assert r.returncode == 2, f"stdout={r.stdout!r} stderr={r.stderr!r}"


def test_subprocess_bare_negative_one_dies_at_shell(tmp_catalog):
    """Documents FINDING 1's root cause for posterity: click has no
    negative-number heuristic for positional arguments, so a bare -1 is
    parsed as an unrecognized option and the process exits nonzero before
    any muse code runs. This is why --all exists; it is not something the
    muse-layer code can intercept or fix."""
    _seed_gguf(tmp_catalog)
    r = _run_cli(tmp_catalog, "test-gguf", "-1")
    assert r.returncode != 0
    assert "no such option" in (r.stdout + r.stderr).lower()
