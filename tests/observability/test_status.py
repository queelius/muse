"""Focused regression tests for observability status capture on multi-GPU hosts."""
from __future__ import annotations

from muse.cli_impl.load_director import LoadDirector
from muse.cli_impl.supervisor import SupervisorState
from muse.observability.events import event_to_row
from muse.observability.status import Candidate, capture
from muse.observability.store import TelemetryStore


class _PartialNvmlProbe:
    """cuda:0 has a transient NVML miss (None), cuda:1 reports 12.0 GB free."""

    def gpu_free_gb(self, card=None):
        if card in (None, "cuda:0"):
            return None
        return 12.0

    def gpu_total_gb(self, card=None):
        return 24.0

    def cpu_free_gb(self):
        return 32.0

    def cpu_total_gb(self):
        return 64.0


def test_status_falls_back_to_next_gpu_pool_and_matches_cuda_costs(tmp_path):
    """Low #15 + Med #6: transient NVML miss on cuda:0 still resolves auto->cuda
    using cuda:1, and unloaded GPU rows surface cuda:0/cuda:1 historical costs."""
    store = TelemetryStore(tmp_path / "telemetry.db")
    try:
        store.insert_many([
            event_to_row("model_load", 10, model_id="llm-a", pool="cuda:0", cold_load_seconds=6.2),
            event_to_row("request", 11, model_id="llm-a", pool="cuda:1", forward_ms=42.5, status=200),
        ])
        director = LoadDirector(
            enable_fn=lambda _: 9001,
            disable_fn=lambda _: None,
            memory_probe=_PartialNvmlProbe(),
            gpu_pools=["cuda:0", "cuda:1"],
        )
        state = SupervisorState(workers=[], device="auto")
        state.director = director
        state.telemetry_store = store

        catalog = {
            "llm-a": Candidate(
                modality="chat/completion",
                device="auto",
                memory_gb=8.0,
                idle_timeout_seconds=300.0,
                max_concurrency=1,
            ),
        }
        doc = capture(state, lambda: catalog, recent=0)
        row, = doc["models"]
        assert row["id"] == "llm-a"
        assert row["pool"] == "cuda"
        assert row["last_cold_load_seconds"] == 6.2
        assert row["last_forward_ms"] == 42.5
    finally:
        store.close()
