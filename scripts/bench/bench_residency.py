"""Compare eviction policies on identical synthetic workloads, without weights.

Run `python -m scripts.bench.bench_residency`. Model sizes are in GiB.
Both pools have 11 GiB of capacity including 1 GiB of reserved headroom.
Each trace starts cold, with each request released before the next.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Literal

from muse.cli_impl.load_director import LoadDirector


SIZES = {"speech": 1, "embed": 1, "vision": 2, "text": 6, "image": 4, "video": 8}
START = ("speech", "embed", "vision", "text")
TRACES = {
    "fits": START * 2,
    "small_reuse": START + ("image", "speech", "embed", "vision"),
    "large_reuse": START + ("image", "text") * 3,
    "video": START + ("video", "speech", "embed", "video"),
}


class _ReplayDirector(LoadDirector):
    """Keep all model metadata in memory and never write synthetic measurements."""

    @staticmethod
    def _catalog_enabled(model_id: str) -> bool:
        return True

    def observed_peak(self, model_id: str, *, observed_peak_bytes: int, device: str) -> None:
        pass


@dataclass(frozen=True)
class Result:
    hits: int
    loads: int
    reloads: int
    unloads: int
    loaded_gb: int
    peak_gb: int


def replay(
    trace: tuple[str, ...], *, policy: Literal["lru", "fewest"], pool: Literal["cpu", "cuda"],
) -> Result:
    """Use the production admission loop with immediate, exact memory release."""
    budget, headroom = 11, 1
    resident: set[str] = set()
    loads: list[str] = []
    unloads = peak = 0

    def free() -> int:
        return budget - sum(SIZES[mid] for mid in resident)

    def enable(mid: str) -> int:
        nonlocal peak
        if mid in resident or SIZES[mid] + headroom > free():
            raise AssertionError(f"invalid admission of {mid} with {free()} GiB free")
        resident.add(mid)
        loads.append(mid)
        peak = max(peak, budget - free())
        return 9000 + len(loads)

    def disable(mid: str) -> None:
        nonlocal unloads
        resident.remove(mid)
        unloads += 1

    director = _ReplayDirector(
        enable_fn=enable, disable_fn=disable, eviction_policy=policy,
        memory_probe=SimpleNamespace(cpu_free_gb=free, gpu_free_gb=free),
        cpu_budget_gb=budget, gpu_budget_gb=budget,
        cpu_headroom_gb=headroom, gpu_headroom_gb=headroom,
    )
    for mid in trace:
        manifest = {"capabilities": {"device": pool, "memory_gb": SIZES[mid]}}
        director.acquire(mid, manifest=manifest)
        director.release(mid)
    return Result(
        hits=len(trace) - len(loads), loads=len(loads), reloads=len(loads) - len(set(loads)),
        unloads=unloads, loaded_gb=sum(SIZES[mid] for mid in loads), peak_gb=peak,
    )


def main() -> None:
    print("simulated pool  trace        policy  hits loads reloads unloads loaded_GiB peak_GiB")
    for pool in ("cpu", "cuda"):
        for name, trace in TRACES.items():
            for policy in ("lru", "fewest"):
                r = replay(trace, policy=policy, pool=pool)
                print(f"{pool:15} {name:12} {policy:7} {r.hits:4} {r.loads:5} {r.reloads:7}"
                      f" {r.unloads:7} {r.loaded_gb:10} {r.peak_gb:8}")


if __name__ == "__main__":
    main()
