"""scripts/check_curated_pins.py against a fake Hub (no network)."""
from __future__ import annotations

import json

from muse.core.curated import CuratedEntry
from scripts.check_curated_pins import (
    HubUnreachable, Pin, RepoError, bundled_pins, check, curated_pins, main,
)

A, B, C = "a" * 40, "b" * 40, "c" * 40


def _entry(id, uri, revision=None, caps=None, code_revision=None, bundled=False):
    return CuratedEntry(
        id=id, bundled=bundled, uri=uri, modality="x/y", size_gb=None,
        description=None, tags=(), capabilities=dict(caps or {}),
        revision=revision, code_revision=code_revision,
    )


def _hub(table):
    calls = []

    def fetch(repo):
        calls.append(repo)
        value = table[repo]
        if isinstance(value, Exception):
            raise value
        return {"sha": value, "lastModified": "2026-11-01T00:00:00.000Z"}

    fetch.calls = calls
    return fetch


def test_curated_pins_cover_uri_entries_and_code_repos():
    pins = curated_pins([
        _entry("gguf", "hf://org/Model-GGUF@q4_k_m", A),
        _entry("remote", "hf://org/remote", B, caps={"trust_remote_code": True,
               "code_repo": "org/code"}, code_revision=C),
        _entry("alias", None, bundled=True),
    ])
    assert pins == [
        Pin("gguf", "org/Model-GGUF", A, "curated"),
        Pin("remote", "org/remote", B, "curated"),
        Pin("remote (code)", "org/code", C, "curated"),
    ]


def test_bundled_pins_include_extra_artifacts_once():
    pins = bundled_pins([
        {"model_id": "m", "hf_repo": "org/m", "revision": A,
         "hf_artifacts": [{"repo_id": "org/m", "revision": A},
                          {"repo_id": "org/base", "revision": B}]},
        {"model_id": "tool", "weights": "none"},
    ])
    assert pins == [Pin("m", "org/m", A, "bundled"), Pin("m", "org/base", B, "bundled")]


def test_check_flags_behind_pins_and_asks_once_per_repo():
    fetch = _hub({"org/x": A, "org/y": C})
    report = check([Pin("x", "org/x", A, "curated"), Pin("y", "org/y", B, "curated"),
                    Pin("y2", "org/y", C, "bundled")], fetch)
    assert [(r["id"], r["behind"]) for r in report["pins"]] == [
        ("x", False), ("y", True), ("y2", False)]
    assert fetch.calls == ["org/x", "org/y"]
    assert report["errors"] == []


def test_refused_repo_is_an_error_row_not_a_failure(capsys):
    fetch = _hub({"org/gone": RepoError("HTTP 404"), "org/x": B})
    code = main([], fetch=fetch, pins=[Pin("gone", "org/gone", A, "curated"),
                                       Pin("x", "org/x", A, "curated")])
    out = capsys.readouterr().out
    assert code == 0
    assert "x" in out and "org/x" in out and A[:12] in out and B[:12] in out
    assert "2026-11-01" in out
    assert "1 of 1 pins behind" in out
    assert "error: gone (org/gone): HTTP 404" in out


def test_json_output_lists_every_pin(capsys):
    fetch = _hub({"org/x": A, "org/y": C})
    assert main(["--json"], fetch=fetch, pins=[Pin("x", "org/x", A, "curated"),
                                               Pin("y", "org/y", B, "curated")]) == 0
    report = json.loads(capsys.readouterr().out)
    assert {r["id"]: r["behind"] for r in report["pins"]} == {"x": False, "y": True}
    behind = next(r for r in report["pins"] if r["behind"])
    assert behind == {"id": "y", "repo": "org/y", "pinned": B, "source": "curated",
                      "current": C, "last_modified": "2026-11-01T00:00:00.000Z",
                      "behind": True}


def test_unreachable_hub_exits_2(capsys):
    fetch = _hub({"org/x": HubUnreachable("timed out")})
    assert main([], fetch=fetch, pins=[Pin("x", "org/x", A, "curated")]) == 2
    assert "cannot reach the Hub" in capsys.readouterr().err


def test_shipped_pins_are_collected_without_network():
    pins = curated_pins() + bundled_pins()
    ids = {p.id for p in pins}
    assert "all-minilm-l6-v2" in ids and "kokoro-82m" in ids
    assert all(len(p.pinned) == 40 for p in pins)

