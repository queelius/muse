import threading
from unittest.mock import MagicMock

import pytest

from muse.observability.sampler import Sampler, VramTracker


def test_sample_once_records(monkeypatch):
    import muse.observability.sampler as smod
    monkeypatch.setattr(smod, "gpu_free_gb", lambda: 3.0)
    monkeypatch.setattr(smod, "cpu_free_gb", lambda: 20.0)
    seen = []
    s = Sampler(interval=999, loaded_fn=lambda: {"m": object()},
                inflight_fn=lambda: 2, record_fn=lambda t, **k: seen.append((t, k)))
    s.sample_once()
    assert seen[0][0] == "sample"
    k = seen[0][1]
    assert k["free_vram_gb"] == 3.0 and k["loaded_count"] == 1 and k["in_flight_count"] == 2


def test_shared_stop_event_stops_the_loop(monkeypatch):
    # Constructing with an external stop_event (the shape run_supervisor's
    # _init_telemetry uses, passing state.stop_event) must let that shared
    # event unblock the sampler loop, same as IdleSweeper's stop_event param.
    import muse.observability.sampler as smod
    monkeypatch.setattr(smod, "gpu_free_gb", lambda: 1.0)
    monkeypatch.setattr(smod, "cpu_free_gb", lambda: 1.0)

    shared = threading.Event()
    s = Sampler(
        interval=0.01,
        loaded_fn=lambda: {},
        inflight_fn=lambda: 0,
        record_fn=lambda t, **k: None,
        stop_event=shared,
    )
    assert s._stop is shared

    s.start()
    shared.set()
    s._thread.join(timeout=2.0)
    assert not s._thread.is_alive()


def test_no_arg_construction_still_works():
    # Backward compatibility: omitting stop_event still gives the sampler
    # its own private Event, and start/stop still function.
    s = Sampler(
        interval=0.01,
        loaded_fn=lambda: {},
        inflight_fn=lambda: 0,
        record_fn=lambda t, **k: None,
    )
    assert isinstance(s._stop, threading.Event)

    s.start()
    s.stop()
    assert s._thread is None


@pytest.mark.parametrize("interval", [0, -1, float("inf"), float("nan")])
def test_rejects_busy_loop_or_unbounded_interval(interval):
    with pytest.raises(ValueError, match="interval"):
        Sampler(
            interval=interval,
            loaded_fn=lambda: {},
            inflight_fn=lambda: 0,
        )


def test_start_never_clears_an_external_shutdown_event():
    shared = threading.Event()
    shared.set()
    s = Sampler(
        interval=1,
        loaded_fn=lambda: {},
        inflight_fn=lambda: 0,
        stop_event=shared,
    )

    assert s.start() is False
    assert shared.is_set()
    assert s._thread is None


def test_private_sampler_can_restart_after_stop():
    s = Sampler(
        interval=0.01,
        loaded_fn=lambda: {},
        inflight_fn=lambda: 0,
    )

    assert s.start() is True
    assert s.stop() is True
    assert s.start() is True
    assert s.stop() is True


def test_stop_retains_thread_handle_when_bounded_join_times_out():
    s = Sampler(
        interval=1,
        loaded_fn=lambda: {},
        inflight_fn=lambda: 0,
        stop_timeout=0.01,
    )
    wedged = MagicMock()
    wedged.is_alive.return_value = True
    s._thread = wedged

    assert s.stop() is False
    assert s._thread is wedged
    wedged.join.assert_called_once_with(timeout=0.01)


def test_start_does_not_claim_restart_while_timed_out_stop_is_unwinding():
    s = Sampler(
        interval=1,
        loaded_fn=lambda: {},
        inflight_fn=lambda: 0,
        stop_timeout=0.01,
    )
    wedged = MagicMock()
    wedged.is_alive.return_value = True
    s._thread = wedged

    assert s.stop() is False
    assert s._stop.is_set()
    assert s.start() is False
    assert s._thread is wedged


def test_stop_clears_an_inert_thread_whose_start_never_completed():
    s = Sampler(
        interval=1,
        loaded_fn=lambda: {},
        inflight_fn=lambda: 0,
    )
    s._thread = threading.Thread(target=lambda: None)

    assert s.stop() is True
    assert s._thread is None


def test_vram_tracker_captures_peak_for_each_active_request(monkeypatch):
    import muse.observability.sampler as smod
    monkeypatch.setattr(smod, "gpu_free_gb", lambda: 4.0)
    monkeypatch.setattr(smod, "gpu_total_gb", lambda: 12.0)
    monkeypatch.setattr(smod, "cpu_free_gb", lambda: 20.0)
    tracker = VramTracker()
    seen = []
    sampler = Sampler(
        interval=10,
        active_interval=0.01,
        loaded_fn=lambda: {},
        inflight_fn=lambda: 0,
        record_fn=lambda event, **fields: seen.append((event, fields)),
        vram_tracker=tracker,
    )

    tracker.begin("request-1")
    sampler.sample_once()

    assert tracker.finish("request-1") == 8.0
    assert seen[0][1]["gpu_used_gb"] == 8.0


def test_vram_tracker_isolates_per_card_peaks_on_multi_gpu(monkeypatch):
    """High #4: multi-GPU requests report only their own card's VRAM, never the sum."""
    import muse.observability.sampler as smod
    from muse.core.memory_probe import GpuCard

    cards = [
        GpuCard(position=0, index=0, name="GPU0", uuid="GPU-0", total_gb=24.0, pool="cuda:0"),
        GpuCard(position=1, index=1, name="GPU1", uuid="GPU-1", total_gb=24.0, pool="cuda:1"),
    ]
    free_by_pos = {0: 6.0, 1: 20.0}  # used: cuda:0 = 18.0 GB, cuda:1 = 4.0 GB
    monkeypatch.setattr(smod._memory_probe, "configured_gpus", lambda: list(cards))
    monkeypatch.setattr(smod, "gpu_free_gb", lambda pos=None: free_by_pos[0 if pos is None else pos])
    monkeypatch.setattr(smod, "gpu_total_gb", lambda pos=None: 24.0)
    monkeypatch.setattr(smod, "cpu_free_gb", lambda: 32.0)

    tracker = VramTracker()
    seen = []
    sampler = Sampler(
        interval=10,
        active_interval=0.01,
        loaded_fn=lambda: {},
        inflight_fn=lambda: 0,
        record_fn=lambda event, **fields: seen.append((event, fields)),
        vram_tracker=tracker,
    )

    tracker.begin("req-a")
    tracker.begin("req-b")
    tracker.begin("req-unobserved")
    sampler.sample_once()

    # Aggregate sample event still reports summed multi-GPU usage (18 + 4 = 22 GB).
    assert seen[0][1]["gpu_used_gb"] == 22.0
    # Per-request finish isolates each model to its own card.
    assert tracker.finish("req-a", pool="cuda:0") == 18.0
    assert tracker.finish("req-b", pool="cuda:1") == 4.0
    # Unknown specific card never falls back to the 22 GB cross-card aggregate.
    assert tracker.finish("req-unobserved", pool="cuda:2") is None


@pytest.mark.parametrize("active_interval", [0, -1, float("inf"), float("nan"), True])
def test_rejects_invalid_active_interval(active_interval):
    with pytest.raises(ValueError, match="active_interval"):
        Sampler(
            interval=1.0,
            active_interval=active_interval,
            loaded_fn=lambda: {},
            inflight_fn=lambda: 0,
        )


def test_vram_tracker_wakes_only_on_zero_to_one_transition():
    wakes = []
    tracker = VramTracker()
    tracker.set_wake_fn(lambda: wakes.append(1))

    tracker.begin("r1")
    tracker.begin("r2")
    tracker.begin("r3")
    assert len(wakes) == 1

    tracker.finish("r1")
    tracker.finish("r2")
    tracker.begin("r4")
    assert len(wakes) == 1

    tracker.finish("r3")
    tracker.finish("r4")
    tracker.begin("r5")
    assert len(wakes) == 2


def test_sampler_throttles_wake_storms_to_active_interval(monkeypatch):
    import time
    import muse.observability.sampler as smod

    monkeypatch.setattr(smod, "gpu_free_gb", lambda: 4.0)
    monkeypatch.setattr(smod, "gpu_total_gb", lambda: 12.0)
    monkeypatch.setattr(smod, "cpu_free_gb", lambda: 20.0)

    timestamps = []
    tracker = VramTracker()
    sampler = Sampler(
        interval=10.0,
        active_interval=0.12,
        loaded_fn=lambda: {},
        inflight_fn=lambda: 0,
        record_fn=lambda _t, **_k: timestamps.append(time.monotonic()),
        vram_tracker=tracker,
    )
    assert sampler.start() is True
    try:
        # Hammer 0->1 transitions every 5ms for ~0.2s; sampling must still be
        # throttled to ~active_interval instead of firing per request.
        deadline = time.monotonic() + 0.2
        idx = 0
        while time.monotonic() < deadline:
            rid = f"req-{idx}"
            idx += 1
            tracker.begin(rid)
            tracker.finish(rid)
            time.sleep(0.005)
    finally:
        assert sampler.stop() is True

    assert 1 <= len(timestamps) <= 4
    for prev, curr in zip(timestamps, timestamps[1:]):
        assert curr - prev >= 0.09


def test_restart_clears_stale_wake_event(monkeypatch):
    import time
    import muse.observability.sampler as smod

    monkeypatch.setattr(smod, "gpu_free_gb", lambda: 4.0)
    monkeypatch.setattr(smod, "gpu_total_gb", lambda: 12.0)
    monkeypatch.setattr(smod, "cpu_free_gb", lambda: 20.0)

    seen = []
    sampler = Sampler(
        interval=10.0,
        active_interval=0.25,
        loaded_fn=lambda: {},
        inflight_fn=lambda: 0,
        record_fn=lambda t, **k: seen.append((t, k)),
    )
    assert sampler.start() is True
    assert sampler.stop() is True
    # Simulate a stale wake left set across stop -> start.
    sampler.wake()
    assert sampler._wake.is_set()
    assert sampler.start() is True
    try:
        assert not sampler._wake.is_set()
        time.sleep(0.05)
        assert seen == []
    finally:
        assert sampler.stop() is True
