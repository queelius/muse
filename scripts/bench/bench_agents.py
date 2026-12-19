"""Replay client choices against Muse's HTTP gateway, gates and real LRU.

Run with python -m scripts.bench.bench_agents. Workers, memory and timing inputs are synthetic.
The benchmark uses a private temporary catalog and runs entirely in-process.
"""
from __future__ import annotations

import argparse
import asyncio
import itertools
import os
import statistics
import tempfile
import time
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from unittest.mock import patch

import httpx

from muse.cli_impl import gateway
from muse.cli_impl.supervisor import SupervisorState
from muse.core import config
from muse.core.catalog_store import _write_catalog
from muse.observability.events import event_to_row
from muse.observability.store import TelemetryStore
from scripts.bench.bench_residency import _ReplayDirector


@dataclass(frozen=True)
class Model:
    modality: str
    pool: str
    gib: float
    load_ms: int
    forward_ms: int


MODELS = {
    "alternate": Model("audio/speech", "cpu", 1, 4000, 150),
    "voice": Model("audio/speech", "cuda", 2, 15000, 200),
    "asr": Model("audio/transcription", "cuda", 1, 5000, 100),
    "draft": Model("image/generation", "cuda", 6, 9000, 500),
    "final": Model("image/generation", "cuda", 9, 19000, 1500),
    "embed-gpu": Model("embedding/text", "cuda", 4, 5000, 20),
    "embed-cpu": Model("embedding/text", "cpu", 1, 1000, 100),
}
START = ("voice", "asr")


@dataclass(frozen=True)
class Job:
    agent: str
    endpoint: str
    accepted: tuple[str, ...]
    max_forward_ms: int = 1000


SPEAK = Job("narrator", "/v1/audio/speech", ("voice",))
ASR = Job("editor", "/v1/audio/transcriptions", ("asr",))
DRAW = Job("artist", "/v1/images/generations", ("draft",))
FINAL = Job("artist", "/v1/images/generations", ("final",), 2000)
INDEX = Job("indexer", "/v1/embeddings", ("embed-gpu", "embed-cpu"))
FAST = Job("indexer", "/v1/embeddings", INDEX.accepted, 40)
# The user can narrow the accepted set despite advisory notes and warm alternatives.
EXPLICIT = Job("narrator", "/v1/audio/speech", ("alternate",))
TRACES = {
    "fits": (DRAW, SPEAK, ASR) * 3,
    "mixed": (DRAW, INDEX, SPEAK, ASR) * 4,
    "tight": (DRAW, FAST, SPEAK, ASR) * 4,
    "grouped": (DRAW,) * 4 + (FAST,) * 4 + (SPEAK,) * 4 + (ASR,) * 4,
    "specific": (SPEAK, EXPLICIT, SPEAK),
    "shift": (DRAW, INDEX, SPEAK, ASR) + (FINAL,) * 3,
}


def choose(job: Job, status: dict) -> str:
    """Example *client* reasoning. The user defines acceptable substitutes."""
    facts = {m["id"]: m for m in status["models"]}
    choices = [facts[mid] for mid in job.accepted if (
        not facts[mid].get("unservable_reason")
        and (facts[mid].get("last_forward_ms") is None
             or facts[mid]["last_forward_ms"] <= job.max_forward_ms)
    )]
    for m in choices:
        if m["loaded"] or m["id"] in status["loading"]:
            return m["id"]
    for m in choices:
        space = status["pools"].get(m.get("pool"), {}).get("loadable_gb")
        if space is not None and m.get("memory_gb") is not None and m["memory_gb"] <= space:
            return m["id"]
    # A mandatory request may require eviction. Let the real director decide.
    if not choices:
        raise ValueError(f"No compatible model for {job.agent}")
    return choices[0]["id"]


class Machine:
    """Simulate exact release and one worker per model, with 1 GiB headroom."""
    def __init__(self) -> None:
        self.external_gpu_gib = 0.0
        self.resident: set[str] = set()
        self.loads: list[str] = []
        self.evictions: list[str] = []
        self.director = _ReplayDirector(
            memory_probe=self, enable_fn=self.enable, disable_fn=self.disable,
            cpu_budget_gb=self.cpu_total_gb(), gpu_budget_gb=self.gpu_total_gb(),
            cpu_headroom_gb=1, gpu_headroom_gb=1,
            eviction_policy="lru",
        )

    def used(self, pool: str) -> float:
        return sum(MODELS[k].gib for k in self.resident if MODELS[k].pool == pool)

    def gpu_total_gb(self) -> float:
        return 11

    def cpu_total_gb(self) -> float:
        return 7

    def gpu_free_gb(self) -> float:
        return self.gpu_total_gb() - self.used("cuda") - self.external_gpu_gib

    def cpu_free_gb(self) -> float:
        return self.cpu_total_gb() - self.used("cpu")

    def enable(self, mid: str) -> int:
        assert mid not in self.resident
        self.loads.append(mid)
        self.resident.add(mid)
        assert self.gpu_free_gb() >= 1 and self.cpu_free_gb() >= 1
        return 9000 + len(self.loads)

    def disable(self, mid: str) -> None:
        self.evictions.append(mid)
        self.resident.remove(mid)


async def respond(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200, headers={"content-type": "application/json", "content-length": "2"},
        stream=httpx.ByteStream(b"{}"),
    )


@contextmanager
def sandbox(
    handler: Callable[[httpx.Request], Awaitable[httpx.Response]] | None = None,
) -> Iterator[tuple[Machine, httpx.ASGITransport]]:
    """Use local manifests and skip runtime validation. Exercise real HTTP admission."""
    manifests = {
        k: {"model_id": k, "hf_repo": f"example/{k}", "modality": m.modality, "backend_path": "muse.fake:Model",
            "capabilities": {"device": m.pool, "memory_gb": m.gib}}
        for k, m in MODELS.items()
    }
    with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
        "MUSE_CATALOG_DIR": tmp, "MUSE_CONFIG": str(Path(tmp) / "config.yaml"),
        "MUSE_QUEUE_TIMEOUT_SECONDS": "0", "MUSE_TELEMETRY_ENABLED": "true",
        "MUSE_TOKEN": "",
        "MUSE_ANONYMOUS_SCOPE": "discovery | inference | batches | telemetry",
    }):
        config.reset_config()
        try:
            (Path(tmp) / "public-model-notes.json").write_text(
                '{"voice":"I usually prefer this voice over alternate."}'
            )
            _write_catalog({k: {"enabled": True, "manifest": m} for k, m in manifests.items()})
            with TelemetryStore(Path(tmp) / "telemetry.db") as store:
                # Known timing observations from a previous, equivalent batch.
                for mid, m in MODELS.items():
                    store.insert_many([
                        event_to_row("model_load", time.time(), model_id=mid, pool=m.pool,
                                     cold_load_seconds=m.load_ms / 1000),
                        event_to_row("request", time.time(), model_id=mid, pool=m.pool,
                                     status=200, forward_ms=m.forward_ms),
                    ])
                machine = Machine()
                director = machine.director
                for mid in START:
                    director.acquire(mid, manifest=manifests[mid])
                    director.release(mid)
                machine.loads.clear()
                state = SupervisorState(director=director, telemetry_store=store)
                worker = httpx.MockTransport(handler or respond)
                with patch.object(gateway, "get_manifest", manifests.__getitem__), \
                     patch.object(gateway, "revalidate_servability", return_value=None), \
                     patch.object(gateway, "_worker_client", lambda timeout: httpx.AsyncClient(transport=worker)):
                    yield machine, httpx.ASGITransport(app=gateway.build_gateway(state=state))
        finally:
            config.reset_config()


@dataclass
class Result:
    completed: int
    blocked: int
    loads: int
    reloads: int
    evictions: int
    load_ms: int
    service_ms: int
    choices: list[str]


async def submit(client: httpx.AsyncClient, job: Job, mid: str) -> httpx.Response:
    # Only payload routing is under test. Workers do no actual media decoding.
    body = {"model": mid, "prompt" if job.endpoint == DRAW.endpoint else "input": "sample"}
    return await client.post(job.endpoint, json=body, headers={"X-Agent": job.agent})


async def replay(trace: tuple[Job, ...], *, observe: bool) -> Result:
    """Interleave agents deterministically. Count modeled work, excluding rejected jobs."""
    with sandbox() as (machine, transport):
        completed = forward_ms = 0
        choices = []
        async with httpx.AsyncClient(transport=transport, base_url="http://muse.test") as client:
            for job in trace:
                if observe:
                    probe = await client.get("/status?recent=0")
                    probe.raise_for_status()
                    mid = choose(job, probe.json())
                else:
                    mid = job.accepted[0]
                choices.append(mid)
                response = await submit(client, job, mid)
                if response.status_code == 503 and response.json()["error"]["code"] == "model_too_large_for_device":
                    continue
                response.raise_for_status()
                assert mid in job.accepted and mid in machine.resident
                assert MODELS[mid].forward_ms <= job.max_forward_ms
                completed += 1
                forward_ms += MODELS[mid].forward_ms
        loads = machine.loads
        load_ms = sum(MODELS[k].load_ms for k in loads)
        return Result(completed, len(trace) - completed, len(loads),
                      len(loads) - len(set(loads) - set(START)), len(machine.evictions),
                      load_ms, load_ms + forward_ms, choices)


async def orders() -> None:
    """All agent orders within one round, then repeat the same order four times."""
    print("mixed workload across all 24 orders: min/median/max")
    for policy in ("gpu", "cpu", "status"):
        # Control for the advantage of having an acceptable CPU alternative.
        index = replace(INDEX, accepted=("embed-cpu",)) if policy == "cpu" else INDEX
        runs = [await replay(order * 4, observe=policy == "status")
                for order in itertools.permutations((DRAW, index, SPEAK, ASR))]
        assert all(r.completed == 16 for r in runs)
        print(f"client={policy}", end=" ")
        for field in ("reloads", "evictions", "service_ms"):
            values = [getattr(r, field) for r in runs]
            print(f"{field}={min(values)}/{statistics.median(values):g}/{max(values)}", end=" ")
        print(flush=True)


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orders", action="store_true", help="also repeat all 24 client orders")
    args = parser.parse_args()
    print("trace    status  done blocked loads reloads evictions load_s service_s")
    for name, jobs in TRACES.items():
        for observe in (False, True):
            r = await replay(jobs, observe=observe)
            print(f"{name:8} {str(observe):7} {r.completed:4} {r.blocked:7} "
                  f"{r.loads:5} {r.reloads:7} {r.evictions:9} {r.load_ms/1000:6.1f} {r.service_ms/1000:9.2f}")

    if args.orders:
        await orders()


if __name__ == "__main__":
    asyncio.run(main())
