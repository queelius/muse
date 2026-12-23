"""LoadDirector beside other programs: a moving per-card limit, and giving way.

The share object is the director's whole view of other programs. Here it is a
stand-in; tests/cli_impl/test_gpu_share.py covers the real one.
"""
from __future__ import annotations

import time

import pytest

from muse.admin.operations import OperationError
from muse.cli_impl.load_director import LoadDirector, LoadEntry

from .test_load_director_multi_gpu import CardsProbe, _manifest


class Share:
    def __init__(self, **limits):
        self.limits = {pool.replace("_", ":"): gb for pool, gb in limits.items()}
        self.capacity = 11.0
        self.wanted: list[tuple] = []

    def limit_gb(self, pool):
        return self.limits.get(pool)

    def capacity_gb(self, pool):
        return self.capacity

    def holders(self, pool):
        return "speech (6.5 GB)"

    def want(self, model_id, gb, pools):
        self.wanted.append((model_id, gb, list(pools)))


def _director(share, *, free=12.0, pools=("cuda",), budget=None):
    """Cards of 12 GB. CardsProbe reports 64 GB of host memory, all free."""
    probe = CardsProbe({("cuda:0" if p == "cuda" else p): free for p in pools},
                       {("cuda:0" if p == "cuda" else p): 12.0 for p in pools})
    ports = iter(range(9100, 9200))
    unloaded: list[str] = []

    def card(pool):
        return "cuda:0" if pool == "cuda" else pool

    def enable(model_id):
        claim = director.in_flight_loads[model_id]
        if claim.pool != "cpu":
            probe.free[card(claim.pool)] -= claim.memory_gb
        return next(ports)

    def disable(model_id):
        unloaded.append(model_id)
        rec = director._evicting[model_id]
        probe.free[card(rec.pool)] += rec.memory_gb

    director = LoadDirector(
        enable_fn=enable, disable_fn=disable, memory_probe=probe, gpu_headroom_gb=0.0,
        gpu_budget_gb=budget, gpu_pools=list(pools), gpu_share=share, cuda_available_fn=lambda: True)
    director._drain_observed_peak_writebacks = lambda: None  # no catalog I/O
    director.probe, director.unloaded, director.wakes = probe, unloaded, []
    director.capacity_listener = lambda: director.wakes.append(1)
    return director


def _resident(director, model_id, gb, *, pool="cuda", port, refcount=0):
    now = time.monotonic() - 100.0
    director.loaded[model_id] = LoadEntry(
        model_id=model_id, worker_port=port, memory_gb=gb, refcount=refcount,
        last_touched_at=now, loaded_at=now, pool=pool)
    if pool != "cpu":
        director.probe.free["cuda:0" if pool == "cuda" else pool] -= gb


def _refused(director, model_id, gb, device="cuda"):
    with pytest.raises(OperationError) as caught:
        director.acquire(model_id, manifest=_manifest(gb, device))
    return caught.value


def test_a_limit_below_free_memory_unloads_idle_models():
    director = _director(Share(cuda=6.0))
    _resident(director, "idle", 4.0, port=9001)
    director.acquire("new", manifest=_manifest(3.0))
    assert director.unloaded == ["idle"] and set(director.loaded) == {"new"}


def test_within_the_limit_nothing_is_unloaded():
    director = _director(Share(cuda=7.0))
    _resident(director, "idle", 4.0, port=9001)
    director.acquire("new", manifest=_manifest(3.0))
    assert director.unloaded == [] and set(director.loaded) == {"idle", "new"}


def test_only_as_many_models_as_the_limit_needs_are_unloaded():
    director = _director(Share(cuda=6.0))
    for number, model in enumerate(("a", "b", "c")):
        _resident(director, model, 2.0, port=9001 + number)
        director.loaded[model].last_touched_at += number
    director.acquire("new", manifest=_manifest(3.0))
    assert director.unloaded == ["a", "b"]


@pytest.mark.parametrize("pools", [("cuda",), ("cuda:0", "cuda:1")])
def test_memory_held_by_others_is_busy_and_names_the_holder(pools):
    share = Share(**{pool.replace(":", "_"): 2.0 for pool in pools})
    director = _director(share, pools=pools)
    _resident(director, "idle", 1.0, pool=pools[0], port=9001)
    error = _refused(director, "new", 3.0)
    assert (error.code, error.status, error.retryable) == ("memory_busy", 503, True)
    assert "speech (6.5 GB)" in error.message
    assert director.unloaded == []  # it would not have helped
    assert share.wanted == [("new", 3.0, list(pools))]


def test_busy_models_count_against_the_limit():
    director = _director(Share(cuda=6.0))
    _resident(director, "busy", 4.0, port=9001, refcount=1)
    _resident(director, "idle", 1.0, port=9002)
    assert _refused(director, "new", 3.0).code == "memory_busy"
    assert director.unloaded == []


def test_loads_in_progress_count_against_the_limit():
    director = _director(Share(cuda=5.0))
    phase, claim = director._decide("first", manifest=_manifest(3.0), bump_refcount=True)
    assert phase == "load" and claim.memory_gb == 3.0
    assert _refused(director, "second", 3.0).code == "memory_busy"


def test_outside_use_waits_only_when_sharing():
    assert _refused(_director(None, free=1.0), "new", 3.0).code == "insufficient_memory"
    assert _refused(_director(Share(cuda=11.0), free=1.0), "new", 3.0).code == "memory_busy"
    pools = ("cuda:0", "cuda:1")
    assert _refused(_director(None, free=1.0, pools=pools), "new", 3.0).code == "insufficient_memory"
    share = Share(cuda_0=11.0, cuda_1=11.0)
    assert _refused(_director(share, free=1.0, pools=pools), "new", 3.0).code == "memory_busy"


def test_a_failed_reading_of_the_limit_changes_nothing():
    director = _director(Share())
    director.acquire("new", manifest=_manifest(3.0))
    assert "new" in director.loaded


def test_the_second_card_is_used_when_the_first_is_held():
    director = _director(Share(cuda_0=1.0, cuda_1=11.0), pools=("cuda:0", "cuda:1"))
    _resident(director, "idle", 1.0, pool="cuda:0", port=9001)
    director.acquire("new", manifest=_manifest(3.0))
    assert director.loaded["new"].pool == "cuda:1" and director.unloaded == []


@pytest.mark.parametrize("pools", [("cuda",), ("cuda:0", "cuda:1")])
def test_larger_than_the_shared_card_is_permanent(pools):
    share = Share(**{pool.replace(":", "_"): 0.0 for pool in pools})
    error = _refused(_director(share, pools=pools), "new", 11.5)
    assert (error.code, error.retryable) == ("model_too_large_for_device", False)
    assert share.wanted == []


def test_a_configured_budget_still_applies():
    error = _refused(_director(Share(cuda=11.0), budget=2.0), "new", 3.0)
    assert error.code == "model_too_large_for_device"


def test_cpu_models_ignore_the_limit_and_are_never_wanted():
    share = Share(cuda=0.0)
    director = _director(share)
    director.acquire("small", manifest=_manifest(3.0, "cpu"))
    assert "small" in director.loaded
    _resident(director, "busy", 1.0, pool="cpu", port=9001, refcount=1)
    director.probe.cpu_free_gb = lambda: 10.0
    assert _refused(director, "large", 20.0, "cpu").code == "memory_busy"
    assert share.wanted == []


def test_a_draining_model_takes_no_new_work():
    share = Share(cuda=11.0)
    director = _director(share)
    _resident(director, "busy", 4.0, port=9001, refcount=1)
    director.set_draining({"busy"})
    assert director.try_acquire_loaded("busy") is None
    error = _refused(director, "busy", 4.0)
    assert (error.code, error.retryable) == ("memory_busy", True)
    assert director.loaded["busy"].refcount == 1 and share.wanted == []
    director.wakes.clear()
    director.set_draining(set())
    assert director.wakes == [1]
    assert director.try_acquire_loaded("busy") == 9001
    assert director.acquire("busy", manifest=_manifest(4.0)) == 9001


def test_draining_includes_models_on_the_same_worker_only():
    director = _director(Share(cuda=11.0))
    _resident(director, "target", 2.0, port=9001)
    _resident(director, "sibling", 2.0, port=9001)
    _resident(director, "other", 2.0, port=9002)
    director.set_draining({"target", "not-loaded"})
    assert director.try_acquire_loaded("sibling") is None
    assert director.try_acquire_loaded("other") == 9002


def test_an_unloaded_model_does_not_stay_draining():
    director = _director(Share(cuda=11.0))
    _resident(director, "gone", 2.0, port=9001)
    director.set_draining({"gone"})
    director.loaded.pop("gone")
    director.probe.free["cuda:0"] += 2.0
    director.acquire("gone", manifest=_manifest(2.0))
    assert director.loaded["gone"].refcount == 1
