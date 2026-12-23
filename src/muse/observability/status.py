"""A read-only inventory. No placement probes, model calls or eviction decisions."""
from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass
from typing import Any, Callable

from muse.cli_impl.load_director import LoadDirector
from muse.core import config
from muse.core.capabilities import node_name
from muse.core.memory_probe import (
    available_capacity_gb, is_gpu_pool, optional_probe_gb, resolve_memory_pool,
)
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
            gpu_pools = list(getattr(director, "gpu_pools", None) or ["cuda"])
            pools = {name: director.pool_snapshot(name) for name in (*gpu_pools, "cpu")}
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
    cards = _cards_by_pool()
    for name, usage in pools.items():
        device = "gpu" if is_gpu_pool(name) else "cpu"
        if name.startswith("cuda:"):
            free = _probe_card(director.memory_probe, "gpu_free_gb", name)
            total = _probe_card(director.memory_probe, "gpu_total_gb", name)
        else:
            free = optional_probe_gb(director.memory_probe, f"{device}_free_gb")
            total = optional_probe_gb(director.memory_probe, f"{device}_total_gb")
        available = available_capacity_gb(
            live_free_gb=free, budget_gb=usage.remaining_gb, headroom_gb=usage.headroom_gb,
        )
        capacity[name] = {
            "total_gb": total,
            "free_gb": free, "budget_gb": usage.budget_gb,
            "headroom_gb": usage.headroom_gb, "reserved_gb": usage.reserved_gb,
            "loadable_gb": None if available is None else max(0, available - usage.reserved_gb),
        }
        if device == "gpu":
            # Which physical card this pool is, and what is loaded on it.
            if name in cards:
                capacity[name]["gpu"] = cards[name]
            capacity[name]["models"] = sorted(
                mid for mid, live in loaded.items() if live["pool"] == name
            )
            # Who else uses the card, when muse shares it (server.gpu_claims).
            share = getattr(director, "gpu_share", None)
            if share is not None:
                capacity[name]["claims"] = share.rows(name)
    gpu_free = next(
        (
            c.get("free_gb")
            for n, c in capacity.items()
            if is_gpu_pool(n) and c.get("free_gb") is not None
        ),
        None,
    )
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
            if live["pool"] in cards:
                row["gpu"] = {k: cards[live["pool"]][k] for k in ("index", "name", "uuid")}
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
    batch_runner = getattr(state, "batch_runner", None)
    batches_summary = (
        batch_runner.summary()
        if batch_runner is not None and callable(getattr(batch_runner, "summary", None))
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
        "batches": batches_summary,
        "pools": capacity,
        "workers": workers,
        "models": rows,
        "dropped_events": get_recorder().dropped,
        "recent": store.recent_events(limit=recent, model=model) if recent else [],
    }


def _cards_by_pool() -> dict[str, dict]:
    """{pool: card facts} for the NVIDIA cards muse uses (empty without NVML)."""
    from muse.core.memory_probe import configured_gpus

    try:
        return {card.pool: card.as_dict() for card in configured_gpus()}
    except Exception:  # noqa: BLE001 - status must render; serve validated this at boot
        return {}


def _probe_card(probe: Any, name: str, pool: str) -> float | None:
    method = getattr(probe, name, None)
    if not callable(method):
        return None
    try:
        value = method(pool)
    except Exception:  # noqa: BLE001
        return None
    return None if value is None else float(value)
