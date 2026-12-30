"""Unit tests for fail-open Rackmutt Node Lease GPU coordination."""
from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any

import httpx
import pytest

from muse.cli_impl.idle_sweeper import IdleSweeper
from muse.cli_impl.load_director import LoadDirector
from muse.cli_impl.rackmutt_lease import RackmuttLeaseManager
from muse.core.memory_probe import GpuCard


class FakeProbe:
    """Mutable per-card memory probe for LoadDirector + lease tests."""

    def __init__(
        self,
        *,
        gpu_free: float | dict[str, float] = 10.0,
        gpu_total: float | dict[str, float] = 12.0,
        cpu_free: float = 32.0,
        cpu_total: float = 64.0,
    ) -> None:
        self.gpu_free = gpu_free
        self.gpu_total = gpu_total
        self.cpu_free = cpu_free
        self.cpu_total = cpu_total

    def gpu_free_gb(self, pool: str | None = None) -> float | None:
        if isinstance(self.gpu_free, dict):
            return self.gpu_free.get(pool or "cuda")
        return self.gpu_free

    def gpu_total_gb(self, pool: str | None = None) -> float | None:
        if isinstance(self.gpu_total, dict):
            return self.gpu_total.get(pool or "cuda")
        return self.gpu_total

    def cpu_free_gb(self) -> float:
        return self.cpu_free

    def cpu_total_gb(self) -> float:
        return self.cpu_total

    def cuda_available(self) -> bool:
        return True


def _gpu_manifest(memory_gb: float = 4.0, *, idle_timeout_seconds: float = 60.0) -> dict[str, Any]:
    return {
        "capabilities": {
            "device": "cuda",
            "memory_gb": memory_gb,
            "idle_timeout_seconds": idle_timeout_seconds,
        },
    }


def _cpu_manifest(memory_gb: float = 1.0) -> dict[str, Any]:
    return {
        "capabilities": {
            "device": "cpu",
            "memory_gb": memory_gb,
        },
    }


def _single_card(index: int = 0) -> list[GpuCard]:
    return [
        GpuCard(
            position=0,
            index=index,
            name="NVIDIA GeForce RTX 3060",
            uuid="GPU-8b2f6051-85e9-c90e-d55a-ce81e53e9786",
            total_gb=12.0,
            pool="cuda",
        ),
    ]


class FakeHub:
    """In-memory Rackmutt Node Lease HTTP responder backed by httpx.MockTransport."""

    def __init__(self, *, expected_key: str = "secret-lease-key-123", on_acquire=None) -> None:
        self.expected_key = expected_key
        self.on_acquire = on_acquire
        self.requests: list[tuple[str, str, dict[str, Any] | None, str | None]] = []
        self.leases: dict[str, dict[str, Any]] = {}
        self._counter = 0
        self._lock = threading.Lock()
        self.next_patch_status: int | None = None

    def handler(self, request: httpx.Request) -> httpx.Response:
        auth = request.headers.get("Authorization")
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        with self._lock:
            self.requests.append((request.method, request.url.path, body, auth))
            if auth != f"Bearer {self.expected_key}":
                return httpx.Response(403, json={"detail": "Invalid key"})

            if request.method == "POST" and request.url.path.endswith("/leases"):
                self._counter += 1
                lease_id = f"l-{self._counter:04d}"
                now = time.time()
                lease = {
                    "id": lease_id,
                    "node_id": request.url.path.split("/")[3],
                    "holder": body["holder"],
                    "gpus": body["gpus"],
                    "reason": body.get("reason", ""),
                    "created_at": now,
                    "expires_at": now + int(body.get("ttl_sec", 180)),
                    "remaining_sec": int(body.get("ttl_sec", 180)),
                }
                self.leases[lease_id] = lease
                if callable(self.on_acquire):
                    self.on_acquire(body)
                return httpx.Response(
                    200,
                    json={"lease": lease, "status": "active", "preempted_jobs": []},
                )

            if request.method == "PATCH" and request.url.path.startswith("/v1/leases/"):
                lease_id = request.url.path.rsplit("/", 1)[1]
                if self.next_patch_status is not None:
                    status = self.next_patch_status
                    self.next_patch_status = None
                    if status == 404:
                        self.leases.pop(lease_id, None)
                    return httpx.Response(status, json={"detail": "forced status"})
                lease = self.leases.get(lease_id)
                if lease is None:
                    return httpx.Response(404, json={"detail": "lease not found"})
                lease["expires_at"] = time.time() + int(body.get("ttl_sec", 180))
                lease["remaining_sec"] = int(body.get("ttl_sec", 180))
                return httpx.Response(200, json={"lease": lease})

            if request.method == "DELETE" and request.url.path.startswith("/v1/leases/"):
                lease_id = request.url.path.rsplit("/", 1)[1]
                lease = self.leases.pop(lease_id, None)
                if lease is None:
                    return httpx.Response(404, json={"detail": "lease not found"})
                return httpx.Response(
                    200,
                    json={"released": lease_id, "node_id": lease["node_id"]},
                )

            return httpx.Response(404, json={"detail": "unknown path"})

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handler), trust_env=False)


def test_acquire_deduplicate_renew_and_release_on_empty_gpu():
    hub = FakeHub()
    mgr = RackmuttLeaseManager(
        hub_url="http://127.0.0.1:8790",
        node_id="gandalf.home",
        lease_key=hub.expected_key,
        cards=_single_card(index=0),
        renew_interval_sec=60.0,
        client=hub.client(),
    )
    ports = {"m1": 9001, "m2": 9002}
    director = LoadDirector(
        enable_fn=lambda mid: ports[mid],
        disable_fn=lambda mid: None,
        memory_probe=FakeProbe(gpu_free=10.0, gpu_total=12.0),
        gpu_pools=["cuda"],
        gpu_lease_manager=mgr,
    )

    try:
        # First GPU model acquires a lease with exact payload.
        assert director.acquire("m1", manifest=_gpu_manifest(3.0)) == 9001
        director.release("m1")
        post_reqs = [r for r in hub.requests if r[0] == "POST"]
        assert len(post_reqs) == 1
        method, path, body, auth = post_reqs[0]
        assert path == "/v1/nodes/gandalf.home/leases"
        assert auth == f"Bearer {hub.expected_key}"
        assert body == {
            "holder": "muse",
            "gpus": ["0"],
            "ttl_sec": 180,
            "preempt": True,
            "wait_sec": 15,
            "reason": "muse model loaded",
        }
        assert mgr.has_lease("cuda")

        # Second model on same GPU reuses the active lease (no second POST).
        assert director.acquire("m2", manifest=_gpu_manifest(3.0)) == 9002
        director.release("m2")
        assert len([r for r in hub.requests if r[0] == "POST"]) == 1

        # Renewal PATCHes the active lease with ttl_sec=180.
        mgr.renew_once()
        patch_reqs = [r for r in hub.requests if r[0] == "PATCH"]
        assert len(patch_reqs) == 1
        assert patch_reqs[0][1] == "/v1/leases/l-0001"
        assert patch_reqs[0][2] == {"ttl_sec": 180}

        # Unloading m1 while m2 remains loaded keeps the lease active.
        claim1 = director.begin_model_disable("m1")
        director.finish_eviction(claim1, success=True)
        assert [r for r in hub.requests if r[0] == "DELETE"] == []
        assert mgr.has_lease("cuda")

        # Idle-unloading the last model (m2) immediately DELETEs the lease.
        director.loaded["m2"].last_touched_at -= 120.0
        sweeper = IdleSweeper(
            director=director,
            catalog_lookup=lambda mid: _gpu_manifest(3.0, idle_timeout_seconds=60.0),
        )
        assert sweeper.tick() == ["m2"]
        del_reqs = [r for r in hub.requests if r[0] == "DELETE"]
        assert len(del_reqs) == 1
        assert del_reqs[0][1] == "/v1/leases/l-0001"
        assert not mgr.has_lease("cuda")
        assert hub.leases == {}
    finally:
        mgr.close()


def test_background_renewer_patches_and_reacquires_on_404():
    hub = FakeHub()
    mgr = RackmuttLeaseManager(
        hub_url="http://127.0.0.1:8790",
        node_id="gandalf.home",
        lease_key=hub.expected_key,
        cards=_single_card(index=0),
        renew_interval_sec=0.05,
        client=hub.client(),
    )
    director = LoadDirector(
        enable_fn=lambda mid: 9001,
        disable_fn=lambda mid: None,
        memory_probe=FakeProbe(gpu_free=10.0, gpu_total=12.0),
        gpu_pools=["cuda"],
        gpu_lease_manager=mgr,
    )
    try:
        # Renewer starts lazily on first acquired lease (no extra thread before load).
        assert mgr._renew_thread is None
        director.warmup("m1", manifest=_gpu_manifest(2.0))
        assert mgr._renew_thread is not None
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if any(r[0] == "PATCH" for r in hub.requests):
                break
            time.sleep(0.02)
        assert any(r[0] == "PATCH" and r[1] == "/v1/leases/l-0001" for r in hub.requests)

        # Simulate lease expiry (404 on PATCH) while model is still loaded -> re-acquire.
        hub.next_patch_status = 404
        mgr.renew_once()
        assert mgr.active_leases()["0"].lease_id == "l-0002"
        assert len([r for r in hub.requests if r[0] == "POST"]) == 2
    finally:
        mgr.close()

    # Shutdown close() releases the active lease.
    assert any(r[0] == "DELETE" and r[1] == "/v1/leases/l-0002" for r in hub.requests)
    assert hub.leases == {}


def test_load_failure_releases_lease_when_gpu_empty():
    hub = FakeHub()
    mgr = RackmuttLeaseManager(
        hub_url="http://127.0.0.1:8790",
        node_id="gandalf.home",
        lease_key=hub.expected_key,
        cards=_single_card(index=0),
        client=hub.client(),
    )

    def failing_enable(_mid: str) -> int:
        raise RuntimeError("boom during worker load")

    director = LoadDirector(
        enable_fn=failing_enable,
        disable_fn=lambda mid: None,
        memory_probe=FakeProbe(gpu_free=10.0, gpu_total=12.0),
        gpu_pools=["cuda"],
        gpu_lease_manager=mgr,
    )

    try:
        with pytest.raises(Exception):
            director.acquire("broken-model", manifest=_gpu_manifest(2.0))

        assert len([r for r in hub.requests if r[0] == "POST"]) == 1
        assert len([r for r in hub.requests if r[0] == "DELETE"]) == 1
        assert not mgr.has_lease("cuda")
        assert hub.leases == {}
    finally:
        mgr.close()


def test_lease_acquired_before_vram_fit_check_allows_preemption():
    """Rackmutt preemption frees VRAM before LoadDirector rejects on free VRAM."""
    probe = FakeProbe(gpu_free=1.0, gpu_total=12.0)

    def simulate_preemption(_body: dict[str, Any]) -> None:
        # Preempted Rackmutt job exits and frees VRAM.
        probe.gpu_free = 10.5

    hub = FakeHub(on_acquire=simulate_preemption)
    mgr = RackmuttLeaseManager(
        hub_url="http://127.0.0.1:8790",
        node_id="gandalf.home",
        lease_key=hub.expected_key,
        cards=_single_card(index=0),
        client=hub.client(),
    )
    director = LoadDirector(
        enable_fn=lambda mid: 9001,
        disable_fn=lambda mid: None,
        memory_probe=probe,
        gpu_pools=["cuda"],
        gpu_lease_manager=mgr,
    )

    try:
        assert director.acquire("m-big", manifest=_gpu_manifest(6.0)) == 9001
        assert mgr.has_lease("cuda")
        assert len([r for r in hub.requests if r[0] == "POST"]) == 1
    finally:
        mgr.close()


def test_lru_pressure_eviction_does_not_flap_lease():
    """Replacing the sole GPU model via LRU eviction keeps the lease without DELETE/re-POST."""
    probe = FakeProbe(gpu_free=10.0, gpu_total=12.0)
    hub = FakeHub()
    mgr = RackmuttLeaseManager(
        hub_url="http://127.0.0.1:8790",
        node_id="gandalf.home",
        lease_key=hub.expected_key,
        cards=_single_card(index=0),
        client=hub.client(),
    )

    def enable_fn(mid: str) -> int:
        probe.gpu_free -= 6.0
        return 9001 if mid == "m1" else 9002

    def disable_fn(_mid: str) -> None:
        probe.gpu_free += 6.0

    director = LoadDirector(
        enable_fn=enable_fn,
        disable_fn=disable_fn,
        memory_probe=probe,
        gpu_pools=["cuda"],
        gpu_lease_manager=mgr,
    )

    try:
        director.warmup("m1", manifest=_gpu_manifest(6.0))
        assert director.acquire("m2", manifest=_gpu_manifest(6.0)) == 9002
        assert len([r for r in hub.requests if r[0] == "POST"]) == 1
        assert [r for r in hub.requests if r[0] == "DELETE"] == []
        assert mgr.has_lease("cuda")
    finally:
        mgr.close()


def test_cpu_model_never_acquires_gpu_lease():
    hub = FakeHub()
    mgr = RackmuttLeaseManager(
        hub_url="http://127.0.0.1:8790",
        node_id="gandalf.home",
        lease_key=hub.expected_key,
        cards=_single_card(index=0),
        client=hub.client(),
    )
    director = LoadDirector(
        enable_fn=lambda mid: 9001,
        disable_fn=lambda mid: None,
        memory_probe=FakeProbe(),
        gpu_pools=["cuda"],
        gpu_lease_manager=mgr,
    )

    assert director.acquire("cpu-model", manifest=_cpu_manifest(1.0)) == 9001
    assert hub.requests == []


def test_fail_open_when_hub_unreachable_or_errors_and_never_leaks_key(caplog):
    secret = "super-secret-lease-token-xyz987"

    def broken_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    mgr = RackmuttLeaseManager(
        hub_url="http://127.0.0.1:18790",
        node_id="gandalf.home",
        lease_key=secret,
        cards=_single_card(index=0),
        client=httpx.Client(transport=httpx.MockTransport(broken_handler), trust_env=False),
    )
    director = LoadDirector(
        enable_fn=lambda mid: 9001,
        disable_fn=lambda mid: None,
        memory_probe=FakeProbe(gpu_free=10.0, gpu_total=12.0),
        gpu_pools=["cuda"],
        gpu_lease_manager=mgr,
    )

    with caplog.at_level(logging.WARNING, logger="muse.cli_impl.rackmutt_lease"):
        assert director.acquire("m1", manifest=_gpu_manifest(3.0)) == 9001

    assert not mgr.has_lease("cuda")
    assert any("continuing fail-open" in rec.message for rec in caplog.records)
    assert secret not in caplog.text
    assert secret not in repr(mgr)

    # Also verify HTTP 409 conflict fails open without leaking key.
    caplog.clear()
    mgr_409 = RackmuttLeaseManager(
        hub_url="http://127.0.0.1:8790",
        node_id="gandalf.home",
        lease_key=secret,
        cards=_single_card(index=0),
        client=httpx.Client(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(409, json={"detail": "non-preemptible conflict"})
            ),
            trust_env=False,
        ),
    )
    director_409 = LoadDirector(
        enable_fn=lambda mid: 9002,
        disable_fn=lambda mid: None,
        memory_probe=FakeProbe(gpu_free=10.0, gpu_total=12.0),
        gpu_pools=["cuda"],
        gpu_lease_manager=mgr_409,
    )
    with caplog.at_level(logging.WARNING, logger="muse.cli_impl.rackmutt_lease"):
        assert director_409.acquire("m2", manifest=_gpu_manifest(3.0)) == 9002
    assert any("HTTP 409" in rec.message for rec in caplog.records)
    assert secret not in caplog.text


def test_secrets_file_and_env_resolution_and_missing_secrets_fail_open(tmp_path, monkeypatch, caplog):
    missing_path = tmp_path / "missing-secrets.json"
    monkeypatch.delenv("RACKMUTT_LEASE_KEY", raising=False)
    monkeypatch.setenv("RACKMUTT_HUB_URL", "http://127.0.0.1:9999/")
    monkeypatch.setenv("RACKMUTT_NODE_ID", "test.node")

    hub = FakeHub(expected_key="file-secret-key")
    mgr_missing = RackmuttLeaseManager(
        secrets_path=missing_path,
        cards=_single_card(index=0),
        client=hub.client(),
    )
    assert mgr_missing.hub_url == "http://127.0.0.1:9999"
    assert mgr_missing.node_id == "test.node"
    with caplog.at_level(logging.WARNING, logger="muse.cli_impl.rackmutt_lease"):
        assert mgr_missing.ensure_lease("cuda") is False
        # Repeated call does not spam warnings.
        assert mgr_missing.ensure_lease("cuda") is False
    assert len(caplog.records) == 1
    assert hub.requests == []

    # Writing secrets.json enables leasing without needing a restart.
    secrets_path = tmp_path / "secrets.json"
    secrets_path.write_text(json.dumps({"lease_key": "file-secret-key"}), encoding="utf-8")
    mgr_file = RackmuttLeaseManager(
        secrets_path=secrets_path,
        cards=_single_card(index=0),
        client=hub.client(),
    )
    try:
        assert mgr_file.ensure_lease("cuda") is True
        assert hub.requests[-1][1] == "/v1/nodes/test.node/leases"
        assert hub.requests[-1][3] == "Bearer file-secret-key"
    finally:
        mgr_file.close()

    # RACKMUTT_LEASE_KEY env var overrides secrets.json.
    monkeypatch.setenv("RACKMUTT_LEASE_KEY", "env-secret-key")
    hub_env = FakeHub(expected_key="env-secret-key")
    mgr_env = RackmuttLeaseManager(
        secrets_path=secrets_path,
        cards=_single_card(index=0),
        client=hub_env.client(),
    )
    try:
        assert mgr_env.ensure_lease("cuda") is True
        assert hub_env.requests[-1][3] == "Bearer env-secret-key"
    finally:
        mgr_env.close()


def test_multi_gpu_independent_leases_by_card_index():
    cards = [
        GpuCard(position=0, index=1, name="GPU B", uuid="GPU-bbb", total_gb=12.0, pool="cuda:0"),
        GpuCard(position=1, index=0, name="GPU A", uuid="GPU-aaa", total_gb=12.0, pool="cuda:1"),
    ]
    hub = FakeHub()
    mgr = RackmuttLeaseManager(
        hub_url="http://127.0.0.1:8790",
        node_id="gandalf.home",
        lease_key=hub.expected_key,
        cards=cards,
        client=hub.client(),
    )
    probe = FakeProbe(
        gpu_free={"cuda:0": 10.0, "cuda:1": 10.0},
        gpu_total={"cuda:0": 12.0, "cuda:1": 12.0},
    )

    def enable_fn(mid: str) -> int:
        pool = director.placed_pool(mid)
        assert pool is not None
        probe.gpu_free[pool] -= 7.0
        return 9001 if mid == "m1" else 9002

    director = LoadDirector(
        enable_fn=enable_fn,
        disable_fn=lambda mid: None,
        memory_probe=probe,
        gpu_pools=["cuda:0", "cuda:1"],
        gpu_lease_manager=mgr,
    )

    try:
        # First model lands on cuda:0 (real nvidia-smi index 1).
        director.acquire("m1", manifest=_gpu_manifest(7.0))
        # Second model doesn't fit on cuda:0, so it lands on cuda:1 (real nvidia-smi index 0).
        director.acquire("m2", manifest=_gpu_manifest(7.0))

        post_gpus = [r[2]["gpus"] for r in hub.requests if r[0] == "POST"]
        assert post_gpus == [["1"], ["0"]]
        assert set(mgr.active_leases()) == {"0", "1"}

        # Release m1 -> only GPU index "1" lease is released; GPU index "0" stays leased.
        director.release("m1")
        claim1 = director.begin_model_disable("m1")
        director.finish_eviction(claim1, success=True)
        assert set(mgr.active_leases()) == {"0"}
        assert len([r for r in hub.requests if r[0] == "DELETE"]) == 1
    finally:
        mgr.close()
