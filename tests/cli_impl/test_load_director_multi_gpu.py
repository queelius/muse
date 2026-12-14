"""LoadDirector placement across several (simulated) NVIDIA cards.

Each card is its own accounting pool ("cuda:0", "cuda:1", ...). The rule:
first card in order where the model fits without eviction, else the first
card where evicting idle models on that card makes it fit, else a capacity
error naming every card's shortfall. No real multi-card host was available;
these tests drive the director through a fake per-card probe.
"""
from __future__ import annotations

import time

import pytest

from muse.admin.operations import OperationError
from muse.cli_impl.load_director import LoadDirector, LoadEntry


class CardsProbe:
    """Per-card free/total memory. Loads and unloads move the numbers."""

    def __init__(self, free: dict[str, float], total: dict[str, float] | None = None):
        self.free = dict(free)
        self.total = dict(total or {pool: 24.0 for pool in free})

    def gpu_free_gb(self, card=None):
        return self.free["cuda:0" if card is None else card]

    def gpu_total_gb(self, card=None):
        return self.total["cuda:0" if card is None else card]

    def cpu_free_gb(self):
        return 64.0

    def cpu_total_gb(self):
        return 64.0


def _manifest(gb: float, device: str = "cuda") -> dict:
    return {"capabilities": {"memory_gb": gb, "device": device}}


def _director(probe, pools, *, affinity=None, ports=None):
    ports = ports if ports is not None else iter(range(9100, 9200))
    disabled: list[str] = []
    director: LoadDirector

    def enable(model_id):
        claim = director.in_flight_loads[model_id]
        pool = "cuda:0" if claim.pool == "cuda" else claim.pool
        if pool in probe.free:
            probe.free[pool] -= claim.memory_gb
        return next(ports)

    def disable(model_id):
        disabled.append(model_id)
        rec = director._evicting.get(model_id)
        if rec is not None and rec.pool in probe.free:
            probe.free[rec.pool] += rec.memory_gb

    director = LoadDirector(
        enable_fn=enable, disable_fn=disable, memory_probe=probe,
        gpu_headroom_gb=0.0, gpu_pools=pools, gpu_affinity_fn=affinity,
    )
    director._drain_observed_peak_writebacks = lambda: None  # no catalog I/O
    return director, disabled


def _resident(director, probe, model_id, pool, gb, *, port, refcount=0):
    now = time.monotonic() - 100.0
    director.loaded[model_id] = LoadEntry(
        model_id=model_id, worker_port=port, memory_gb=gb, refcount=refcount,
        last_touched_at=now, loaded_at=now, pool=pool,
    )


POOLS = ["cuda:0", "cuda:1", "cuda:2"]


def test_prefers_the_first_card_that_fits():
    probe = CardsProbe({"cuda:0": 10.0, "cuda:1": 10.0, "cuda:2": 10.0})
    director, _ = _director(probe, POOLS)
    director.acquire("m", manifest=_manifest(4.0))
    assert director.loaded["m"].pool == "cuda:0"


def test_first_fit_without_eviction_skips_a_full_card():
    probe = CardsProbe({"cuda:0": 2.0, "cuda:1": 3.0, "cuda:2": 10.0})
    director, disabled = _director(probe, POOLS)
    _resident(director, probe, "idle0", "cuda:0", 6.0, port=9001)
    director.acquire("m", manifest=_manifest(4.0))
    # cuda:0 could fit after evicting idle0, but cuda:2 fits with no eviction.
    assert director.loaded["m"].pool == "cuda:2"
    assert disabled == []
    assert "idle0" in director.loaded


def test_auto_model_on_a_gpu_host_is_placed_on_a_card():
    probe = CardsProbe({"cuda:0": 1.0, "cuda:1": 10.0})
    director, _ = _director(probe, POOLS[:2])
    director.acquire("m", manifest=_manifest(4.0, device="auto"))
    assert director.loaded["m"].pool == "cuda:1"


def test_first_fit_with_eviction_evicts_only_on_the_chosen_card():
    probe = CardsProbe({"cuda:0": 1.0, "cuda:1": 2.0, "cuda:2": 0.5})
    director, disabled = _director(probe, POOLS)
    _resident(director, probe, "idle0", "cuda:0", 5.0, port=9001)
    _resident(director, probe, "busy1", "cuda:1", 8.0, port=9002, refcount=1)
    _resident(director, probe, "idle2", "cuda:2", 9.0, port=9003)
    director.acquire("m", manifest=_manifest(4.0))
    assert director.loaded["m"].pool == "cuda:0"
    assert disabled == ["idle0"]
    assert {"busy1", "idle2"} <= set(director.loaded)


def test_eviction_on_one_card_never_admits_a_load_on_another():
    probe = CardsProbe({"cuda:0": 1.0, "cuda:1": 3.0})
    director, disabled = _director(probe, POOLS[:2])
    _resident(director, probe, "idle0", "cuda:0", 2.0, port=9001)
    with pytest.raises(OperationError) as exc:
        director.acquire("m", manifest=_manifest(4.0))
    # 1 + 2 GB on cuda:0 and 3 GB on cuda:1: neither card alone fits 4 GB,
    # so nothing is evicted even though the cards together have 6 GB.
    assert disabled == []
    # Nothing in muse is busy, so nothing muse does will free the cards.
    assert exc.value.code == "insufficient_memory"
    assert exc.value.retryable is False
    assert exc.value.details["required_gb"] == 4.0
    assert [c["pool"] for c in exc.value.details["pools"]] == ["cuda:0", "cuda:1"]
    assert exc.value.details["pools"][0]["short_gb"] == 1.0
    message = str(exc.value)
    assert "on any GPU" in message
    assert "cuda:0: 1.00 GB loadable + 2.00 GB idle" in message
    assert "short 1.00 GB" in message
    assert "cuda:1: 3.00 GB loadable + 0.00 GB idle" in message


def test_model_larger_than_every_card_is_permanent():
    probe = CardsProbe({"cuda:0": 8.0, "cuda:1": 8.0}, {"cuda:0": 8.0, "cuda:1": 12.0})
    director, _ = _director(probe, POOLS[:2])
    with pytest.raises(OperationError) as exc:
        director.acquire("m", manifest=_manifest(16.0))
    assert exc.value.retryable is False
    assert "of 12.00 GB capacity" in str(exc.value)


def test_busy_card_makes_the_failure_retryable():
    probe = CardsProbe({"cuda:0": 1.0, "cuda:1": 1.0})
    director, _ = _director(probe, POOLS[:2])
    _resident(director, probe, "busy", "cuda:0", 6.0, port=9001, refcount=1)
    with pytest.raises(OperationError) as exc:
        director.acquire("m", manifest=_manifest(4.0))
    assert exc.value.retryable is True


def test_in_flight_reservations_are_per_card():
    import threading

    from muse.cli_impl.load_director import InFlightLoad

    probe = CardsProbe({"cuda:0": 6.0, "cuda:1": 6.0})
    director, _ = _director(probe, POOLS[:2])
    director.in_flight_loads["other"] = InFlightLoad(
        event=threading.Event(), memory_gb=4.0, pool="cuda:0",
    )
    decision = director._decide("m", manifest=_manifest(4.0))
    assert decision[0] == "load"
    assert decision[1].pool == "cuda:1"
    director.in_flight_loads.pop("m")


def test_colocated_model_goes_to_its_workers_card():
    probe = CardsProbe({"cuda:0": 20.0, "cuda:1": 6.0})
    asked = []

    def affinity(model_id):
        asked.append(model_id)
        return "cuda:1" if model_id == "lora" else None

    director, _ = _director(probe, POOLS[:2], affinity=affinity)
    director.acquire("lora", manifest=_manifest(4.0))
    assert director.loaded["lora"].pool == "cuda:1"
    assert asked == ["lora"]


def test_colocated_model_is_admitted_against_that_card_only():
    probe = CardsProbe({"cuda:0": 20.0, "cuda:1": 2.0})
    director, disabled = _director(probe, POOLS[:2], affinity=lambda m: "cuda:1")
    with pytest.raises(OperationError) as exc:
        director.acquire("lora", manifest=_manifest(4.0))
    assert "cuda:0" not in str(exc.value)
    assert disabled == []


def test_loaded_model_stays_where_it_is():
    probe = CardsProbe({"cuda:0": 20.0, "cuda:1": 20.0})
    director, _ = _director(probe, POOLS[:2])
    _resident(director, probe, "m", "cuda:1", 4.0, port=9001)
    assert director.acquire("m", manifest=_manifest(4.0)) == 9001
    assert director.loaded["m"].pool == "cuda:1"


def test_cpu_models_are_unaffected():
    probe = CardsProbe({"cuda:0": 20.0, "cuda:1": 20.0})
    director, _ = _director(probe, POOLS[:2])
    director.acquire("c", manifest=_manifest(2.0, device="cpu"))
    assert director.loaded["c"].pool == "cpu"


def test_oom_recovery_evicts_on_the_requesters_card():
    probe = CardsProbe({"cuda:0": 1.0, "cuda:1": 1.0})
    director, disabled = _director(probe, POOLS[:2])
    _resident(director, probe, "req", "cuda:1", 4.0, port=9001, refcount=1)
    _resident(director, probe, "idle0", "cuda:0", 4.0, port=9002)
    _resident(director, probe, "idle1", "cuda:1", 4.0, port=9003)
    assert director.evict_one_idle_sibling("req", pool="cuda") == "idle1"
    assert disabled == ["idle1"]


def test_measurements_stay_keyed_cuda():
    probe = CardsProbe({"cuda:0": 20.0, "cuda:1": 20.0})
    director, _ = _director(probe, POOLS[:2])
    director.observed_peak("m", observed_peak_bytes=1024, device="cuda:1")
    assert ("m", "cuda") in director._pending_writebacks


def test_adopted_worker_keeps_its_card():
    probe = CardsProbe({"cuda:0": 20.0, "cuda:1": 20.0})
    director, _ = _director(probe, POOLS[:2])
    assert director.adopt_worker(
        "m", worker_port=9001, manifest=_manifest(4.0), pool="cuda:1",
    )
    assert director.loaded["m"].pool == "cuda:1"


def test_single_card_keeps_the_cuda_pool():
    """One card: the historical "cuda" pool and decision path, unchanged."""
    probe = CardsProbe({"cuda:0": 10.0})
    director, _ = _director(probe, None)
    assert director.gpu_pools == ["cuda"]
    director.acquire("m", manifest=_manifest(4.0))
    assert director.loaded["m"].pool == "cuda"


# ---------- supervisor side: which card a shared worker is on -------------

def test_shared_worker_gpu_pool_follows_same_venv_worker(monkeypatch):
    from muse.admin import operations
    from muse.cli_impl.supervisor import SupervisorState, WorkerSpec

    spec = WorkerSpec(models=["base"], python_path="/venv/py", port=9001, gpu_pool="cuda:1")
    spec.status = "running"
    state = SupervisorState(workers=[spec], device="auto")
    monkeypatch.setattr(operations, "_catalog_python_path", lambda mid: "/venv/py")
    assert operations.shared_worker_gpu_pool(state, "sibling") == "cuda:1"
    monkeypatch.setattr(operations, "_catalog_python_path", lambda mid: "/other/py")
    monkeypatch.setattr(operations, "_colocation_group", lambda mid: None)
    assert operations.shared_worker_gpu_pool(state, "stranger") is None


def test_gpu_model_never_joins_a_worker_on_another_card():
    from muse.admin import operations
    from muse.cli_impl.supervisor import SupervisorState, WorkerSpec

    state = SupervisorState(workers=[], device="auto")
    state.director = type("D", (), {"gpu_pools": ["cuda:0", "cuda:1"]})()
    on1 = WorkerSpec(models=["a"], python_path="/p", port=1, gpu_pool="cuda:1")
    cpu = WorkerSpec(models=["b"], python_path="/p", port=2)
    assert operations._same_card(state, on1, "cuda:1")
    assert not operations._same_card(state, on1, "cuda:0")
    assert not operations._same_card(state, cpu, "cuda:0")
    assert operations._same_card(state, on1, None)  # a CPU model may join
    state.director.gpu_pools = ["cuda"]
    assert operations._same_card(state, cpu, "cuda")  # single card: unchanged
