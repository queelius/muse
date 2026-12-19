"""measured_under stamps, staleness on read, and the restart-on-new-stamp rule."""
from __future__ import annotations

import json

import pytest

import muse
from muse.core import config
from muse.core.provenance import ModelRevision
from muse.observability import profiles as P

MID = "demo-model"


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSE_CATALOG_DIR", str(tmp_path))
    config.reset_config()
    state = {
        "rev": ModelRevision(MID, "a" * 40, (), "digest1"),
        "row": {},
    }
    monkeypatch.setattr(muse, "__version__", "1.0.0")

    def set_version(v):
        monkeypatch.setattr(muse, "__version__", v)

    monkeypatch.setattr("muse.core.provenance.lookup_revision", lambda mid: state["rev"])
    monkeypatch.setattr(
        "muse.core.catalog_store.read_catalog_snapshot", lambda: {MID: state["row"]},
    )
    state["set_version"] = set_version
    yield state
    config.reset_config()


def _hot(ms):
    P.record_request_observation(
        model_id=MID, pool="cuda", status=200, cold=False, forward_ms=ms,
    )


def _cuda():
    return P.load_profiles(model=MID)[MID]["cuda"]


def test_matching_stamp_is_not_stale(env):
    _hot(100.0)
    prof = _cuda()
    assert prof["stale"] is False
    assert "stale_reasons" not in prof
    assert prof["measured_under"] == {
        "muse_version": "1.0.0", "revision": "a" * 40, "artifacts": "digest1",
        "pool": "cuda", "device_override": None, "gpu_layers_override": None,
    }
    assert "updated_at" in prof


@pytest.mark.parametrize("change, reason", [
    (lambda s: s["set_version"]("1.1.0"), "muse_version: 1.0.0 -> 1.1.0"),
    (lambda s: s.update(rev=ModelRevision(MID, "b" * 40, (), "digest1")),
     f"revision: {'a' * 40} -> {'b' * 40}"),
    (lambda s: s.update(rev=ModelRevision(MID, "a" * 40, (), "digest2")),
     "artifacts: digest1 -> digest2"),
    (lambda s: s.update(row={"device_override": "cpu"}), "device_override: none -> cpu"),
    (lambda s: s.update(row={"gpu_layers_override": 20}), "gpu_layers_override: none -> 20"),
])
def test_each_mismatch_has_its_reason(env, change, reason):
    _hot(100.0)
    change(env)
    prof = _cuda()
    assert prof["stale"] is True
    assert prof["stale_reasons"] == [reason]
    assert prof["hot_p50_ms"] == 100.0  # numbers stay, labelled


def test_unstamped_profile_is_stale(env):
    P.profiles_path().write_text(json.dumps(
        {MID: {"cuda": {"hot_p50_ms": 50.0, "samples": 3}}},
    ))
    prof = _cuda()
    assert prof["stale"] is True
    assert prof["stale_reasons"] == ["unstamped"]
    assert prof["hot_p50_ms"] == 50.0


def test_new_stamp_restarts_samples(env):
    for ms in (100.0, 200.0, 300.0):
        _hot(ms)
    assert _cuda()["hot_samples"] == 3
    env["set_version"]("2.0.0")
    _hot(1000.0)
    prof = _cuda()
    assert prof["stale"] is False
    assert prof["hot_samples"] == 1
    assert prof["samples"] == 1
    assert prof["hot_p50_ms"] == 1000.0
    assert prof["measured_under"]["muse_version"] == "2.0.0"


def test_unstamped_entry_restarts_on_new_observation(env):
    P.profiles_path().write_text(json.dumps(
        {MID: {"cuda": {"hot_p50_ms": 50.0, "hot_samples": 9, "samples": 9,
                        "peak_vram_gb": 9.9}}},
    ))
    _hot(70.0)
    prof = _cuda()
    assert prof["hot_samples"] == 1 and prof["hot_p50_ms"] == 70.0
    assert "peak_vram_gb" not in prof


def test_probe_keeps_hot_stats_under_same_stamp(env):
    _hot(100.0)
    out = P.record_probe_profile(MID, pool="cuda", load_seconds=2.0, peak_bytes=2 * 1024 ** 3)
    assert out["stale"] is False
    prof = _cuda()
    assert prof["hot_samples"] == 1 and prof["cold_load_ms"] == 2000.0


def test_sync_does_not_mix_into_stamped_entry(env):
    _hot(100.0)
    catalog = {MID: {"measurements": {"cuda": {"peak_bytes": 8 * 1024 ** 3, "load_seconds": 9.0}}}}
    synced = P.sync_profiles_from_sources(catalog=catalog)
    assert "actual_vram_gb" not in synced[MID]["cuda"]
    assert synced[MID]["cuda"]["stale"] is False


def test_profile_for_model_never_crosses_pools():
    allp = {MID: {"cuda": {"cold_load_ms": 1.0}}}
    assert P.profile_for_model(MID, "cpu", all_profiles=allp) is None
    assert P.profile_for_model(MID, "mps", all_profiles=allp) is None
    assert P.profile_for_model(MID, "cuda", all_profiles=allp)["pool"] == "cuda"
    assert P.profile_for_model(MID, None, all_profiles=allp)["pool"] == "cuda"
    both = {MID: {"cuda": {}, "cpu": {}}}
    assert P.profile_for_model(MID, None, all_profiles=both) is None
    assert P.profile_for_model(MID, "mps", all_profiles=both)["pool"] == "cpu"


def test_llms_line_marks_stale():
    from muse.core.capabilities import _model_line

    base = {"id": MID, "loaded": True, "quality_tier": "good"}
    fresh = _model_line({**base, "profile": {"hot_p50_ms": 1200.0, "stale": False}})
    stale = _model_line({**base, "profile": {"hot_p50_ms": 1200.0, "stale": True}})
    assert "hot ~1.2s" in fresh and "(stale)" not in fresh
    assert "hot ~1.2s (stale)" in stale


def test_profile_writes_are_atomic_without_fsync(env, monkeypatch):
    import os

    replaced: list[tuple[str, str]] = []
    real_replace = os.replace

    def spy_replace(src, dst):
        replaced.append((str(src), str(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)
    monkeypatch.setattr(
        os, "fsync", lambda _fd: pytest.fail("profiles cache write must not call os.fsync"),
    )

    written = P.record_request_observations([
        {"type": "sample", "free_vram_gb": 10.0},
        {"type": "request", "model_id": MID, "pool": "cuda", "status": 500, "cold": False},
        {
            "type": "request",
            "model_id": MID,
            "pool": "cuda",
            "status": 200,
            "cold": False,
            "forward_ms": 110.0,
            "peak_vram_gb": 4.2,
            "solo_gpu": True,
        },
        {
            "type": "request",
            "model_id": MID,
            "pool": "cuda",
            "status": 200,
            "cold": False,
            "forward_ms": 130.0,
        },
    ])
    assert written == 2
    assert len(replaced) == 1
    assert replaced[0][1] == str(P.profiles_path())
    prof = _cuda()
    assert prof["hot_samples"] == 2
    assert prof["hot_p50_ms"] == 120.0
    assert prof["actual_vram_gb"] == 4.2


def test_sync_profiles_normalizes_multi_gpu_pools(env):
    """Multi-GPU pool tags (cuda:0, cuda:1) merge into the single 'cuda' bucket."""
    class _StubTelemetryStore:
        def recent_requests(self, *, since_ts: float = 0.0, limit: int = 5000):
            return [
                {
                    "model_id": MID,
                    "pool": "cuda:1",
                    "status": 200,
                    "cold": False,
                    "forward_ms": 140.0,
                    "peak_vram_gb": 5.0,
                    "ts": 1_700_000_002.0,
                },
                {
                    "model_id": MID,
                    "pool": "cuda:0",
                    "status": 200,
                    "cold": True,
                    "load_ms": 1200.0,
                    "latency_ms": 1350.0,
                    "peak_vram_gb": 4.5,
                    "ts": 1_700_000_001.0,
                },
            ]

    catalog = {
        MID: {
            "measurements": {
                "cuda:0": {
                    "weights_bytes": 2 * 1024 ** 3,
                    "load_seconds": 1.5,
                },
            },
        },
    }
    synced = P.sync_profiles_from_sources(
        catalog=catalog, telemetry_store=_StubTelemetryStore(),
    )
    assert set(synced[MID].keys()) == {"cuda"}
    prof = synced[MID]["cuda"]
    assert prof["samples"] == 2
    assert prof["cold_samples"] == 1
    assert prof["hot_samples"] == 1
    assert prof["weights_gb"] == 2.0
    assert prof["peak_vram_gb"] == 4.5
