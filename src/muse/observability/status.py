"""A read-only inventory. No placement probes, model calls or eviction decisions."""
from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass
from typing import Any, Callable

from muse.cli_impl.load_director import LoadDirector
from muse.core import config
from muse.core.capabilities import node_name
from muse.core.memory_probe import available_capacity_gb, optional_probe_gb, resolve_memory_pool
from muse.core.model_notes import operator_notes
from muse.observability.profiles import load_profiles, profile_for_model
from muse.observability.recorder import get_recorder


@dataclass(frozen=True)
class Candidate:
    modality: str
    device: str | None
    memory_gb: float | None
    idle_timeout_seconds: float | None
    max_concurrency: int | None


Inventory = Callable[[], dict[str, Candidate]]


def capture(state: Any, inventory: Inventory, *, recent: int, model: str | None = None) -> dict:
    """Sample volatile fields under the director lock. Keep I/O outside it."""
    director = state.director
    store = state.telemetry_store
    gate = getattr(state, "concurrency_gate", None)
    depths = gate.depths() if gate is not None else {}
    catalog = inventory()
    notes = operator_notes()
    all_profiles = load_profiles()
    with getattr(state, "lock", contextlib.nullcontext()):
        reasons = dict(getattr(state, "unservable_reasons", {}))
        now_mono = time.monotonic()
        workers = []
        worker_by_model: dict[str, dict[str, Any]] = {}
        for spec in getattr(state, "workers", ()):
            spec_models = list(getattr(spec, "models", ()))
            proc_lock = getattr(spec, "process_lock", None)
            with (proc_lock if proc_lock is not None else contextlib.nullcontext()):
                process = getattr(spec, "process", None)
                pid = getattr(process, "pid", None) if process is not None else None
            last_spawn = getattr(spec, "last_spawn_at", None)
            uptime = (
                round(max(0.0, now_mono - last_spawn), 3)
                if isinstance(last_spawn, (int, float)) and last_spawn
                else None
            )
            worker_row = {
                "port": getattr(spec, "port", None),
                "models": spec_models,
                "pid": pid if isinstance(pid, int) else None,
                "uptime_seconds": uptime,
                "restart_count": getattr(spec, "restart_count", 0),
                "status": getattr(spec, "status", None),
            }
            if model is None or model in spec_models:
                workers.append(worker_row)
            for mid in spec_models:
                worker_by_model[mid] = worker_row

    pools = {}
    busy = set()
    with getattr(director, "lock", contextlib.nullcontext()):
        if isinstance(director, LoadDirector):
            pools = {name: director.pool_snapshot(name) for name in ("cuda", "cpu")}
            busy = director._busy_worker_ports_locked()
        loading = sorted(director.in_flight_loads)
        loaded = {
            mid: {
                "pool": entry.pool, "memory_gb": entry.memory_gb,
                "active": getattr(entry, "refcount", 0),
                "worker_busy": getattr(entry, "worker_port", None) in busy,
                "last_used": entry.last_touched_at,
            }
            for mid, entry in director.loaded.items()
        }

    # Read the director's own probe, including in simulations. Estimates are
    # advisory: a different client may consume space before the next POST.
    capacity = {}
    for name, usage in pools.items():
        device = "gpu" if name == "cuda" else "cpu"
        free = optional_probe_gb(director.memory_probe, f"{device}_free_gb")
        available = available_capacity_gb(
            live_free_gb=free, budget_gb=usage.remaining_gb, headroom_gb=usage.headroom_gb,
        )
        capacity[name] = {
            "total_gb": optional_probe_gb(director.memory_probe, f"{device}_total_gb"),
            "free_gb": free, "budget_gb": usage.budget_gb,
            "headroom_gb": usage.headroom_gb, "reserved_gb": usage.reserved_gb,
            "loadable_gb": None if available is None else max(0, available - usage.reserved_gb),
        }
    gpu_free = capacity.get("cuda", {}).get("free_gb")
    rows = []
    now = time.monotonic()
    for mid in sorted(set(catalog) | set(loaded) | set(loading) | set(depths)):
        if model is not None and mid != model:
            continue
        live = loaded.get(mid)
        facts = catalog.get(mid)
        row = {"id": mid, "loaded": live is not None, "queue_depth": depths.get(mid, 0)}
        if facts:
            device = facts.device
            pool = None
            if device and (device != "auto" or gpu_free is not None):
                pool = resolve_memory_pool(device, gpu_free_gb=gpu_free)
            row.update(modality=facts.modality, pool=pool, memory_gb=facts.memory_gb,
                       idle_timeout_seconds=facts.idle_timeout_seconds,
                       max_concurrency=facts.max_concurrency)
        if live:
            row.update(live)
            last_used = row.pop("last_used")
            idle = max(0, now - last_used) if live["active"] == 0 else None
            timeout = row.get("idle_timeout_seconds")
            row["idle_seconds"] = round(idle, 3) if idle is not None else None
            row["idle_remaining_seconds"] = (
                round(max(0, timeout - idle), 3) if idle is not None and timeout else None
            )
        elif mid in reasons:
            row["unservable_reason"] = reasons[mid]
        if mid in worker_by_model:
            w = worker_by_model[mid]
            row["worker_port"] = w["port"]
            row["worker_pid"] = w["pid"]
            row["worker_status"] = w["status"]
            row["worker_uptime_seconds"] = w["uptime_seconds"]
            row["worker_restart_count"] = w["restart_count"]
        if mid in notes:
            row["operator_note"] = notes[mid]
        if row.get("pool"):
            row.update(store.last_costs(mid, row["pool"]))
        if prof := profile_for_model(mid, row.get("pool"), all_profiles=all_profiles):
            row["profile"] = prof
        rows.append(row)
    submit_runner = getattr(state, "submit_runner", None)
    submit_queue = (
        submit_runner.summary()
        if submit_runner is not None and callable(getattr(submit_runner, "summary", None))
        else {"active_batches": 0, "queued_steps": 0, "running_steps": 0}
    )
    return {
        "node": node_name(state),
        "generated_at": time.time(),
        "eviction_policy": getattr(director, "eviction_policy", None),
        "idle_sweep_interval_seconds": getattr(
            getattr(state, "idle_sweeper", None), "interval_seconds",
            config.get("server.idle_sweep_interval_seconds"),
        ),
        "active": sum(m["active"] for m in loaded.values()),
        "waiting": sum(depths.values()),
        "loading": loading,
        "submit_queue": submit_queue,
        "pools": capacity,
        "workers": workers,
        "models": rows,
        "dropped_events": get_recorder().dropped,
        "recent": store.recent_events(limit=recent, model=model) if recent else [],
    }
