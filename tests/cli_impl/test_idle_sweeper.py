"""Tests for IdleSweeper: per-model idle-timeout eviction (v0.40.1).

Task A of the v0.40.1 plan. The sweeper is a CLIENT of LoadDirector's
public surface (`director.lock`, `director.loaded`, `director.disable_fn`,
`director.memory_probe`, `director.recent_decisions`); no source-side
changes to LoadDirector itself.

These tests drive `tick()` directly so we don't depend on the real
thread loop; the loop is exercised separately in
TestThreadLoop / TestStopEventExitsThreadPromptly.
"""
from __future__ import annotations

import threading
import time
from unittest.mock import MagicMock

import pytest

from muse.cli_impl.idle_sweeper import IdleSweeper
from muse.cli_impl.load_director import (
    DecisionLogEntry,
    LoadDirector,
    LoadEntry,
)


# ----------------------------------------------------------------------
# Test helpers
# ----------------------------------------------------------------------

def _make_probe(gpu_free: float = 32.0, cpu_free: float = 64.0) -> MagicMock:
    """Default probe: deterministic free values."""
    probe = MagicMock()
    probe.gpu_free_gb.return_value = gpu_free
    probe.cpu_free_gb.return_value = cpu_free
    return probe


def _manifest(
    *,
    memory_gb: float = 0.5,
    device: str = "cpu",
    idle_timeout_seconds: float | None = 10.0,
) -> dict:
    caps: dict = {"memory_gb": memory_gb, "device": device}
    if idle_timeout_seconds is not None:
        caps["idle_timeout_seconds"] = idle_timeout_seconds
    return {
        "model_id": "fake-model",
        "modality": "audio/speech",
        "capabilities": caps,
    }


def _director(*, enable_fn=None, disable_fn=None, probe=None) -> LoadDirector:
    return LoadDirector(
        enable_fn=enable_fn or MagicMock(return_value=9001),
        disable_fn=disable_fn or MagicMock(),
        memory_probe=probe or _make_probe(),
    )


def _preload(
    director: LoadDirector,
    model_id: str,
    *,
    memory_gb: float = 0.5,
    refcount: int = 0,
    last_touched_at: float | None = None,
    worker_port: int = 9001,
) -> LoadEntry:
    """Inject a LoadEntry directly so we don't depend on acquire() success."""
    now = time.monotonic()
    entry = LoadEntry(
        model_id=model_id,
        worker_port=worker_port,
        memory_gb=memory_gb,
        refcount=refcount,
        last_touched_at=last_touched_at if last_touched_at is not None else now,
        loaded_at=now,
    )
    with director.lock:
        director.loaded[model_id] = entry
    return entry


def _catalog_lookup_factory(catalog: dict[str, dict]):
    """Build a catalog_lookup callable that raises KeyError on missing ids
    (matching the sweeper's silent-skip contract)."""
    def lookup(model_id: str) -> dict:
        return catalog[model_id]
    return lookup


# ----------------------------------------------------------------------
# A3.1: idle candidate (refcount=0, last_touched > timeout)
# ----------------------------------------------------------------------

class TestEvictsIdleCandidateWithRefcountZero:
    def test_evicts_idle_candidate_with_refcount_zero(self):
        disable_fn = MagicMock()
        director = _director(disable_fn=disable_fn)

        # Preload with last_touched_at well in the past (15s ago) and an
        # idle_timeout_seconds of 10. Eligible.
        _preload(
            director,
            "fake-model",
            last_touched_at=time.monotonic() - 15.0,
        )
        catalog = {"fake-model": _manifest(idle_timeout_seconds=10.0)}

        sweeper = IdleSweeper(
            director=director,
            catalog_lookup=_catalog_lookup_factory(catalog),
        )

        evicted = sweeper.tick()

        assert evicted == ["fake-model"]
        disable_fn.assert_called_once_with("fake-model")
        with director.lock:
            assert "fake-model" not in director.loaded


# ----------------------------------------------------------------------
# A3.2: skip when no idle_timeout_seconds set
# ----------------------------------------------------------------------

class TestSkipsModelWithNoIdleTimeout:
    def test_skips_model_with_no_idle_timeout(self):
        disable_fn = MagicMock()
        director = _director(disable_fn=disable_fn)

        # Last touched hours ago; would be evicted if a timeout existed.
        _preload(
            director,
            "fake-model",
            last_touched_at=time.monotonic() - 3600.0,
        )
        # Manifest has NO idle_timeout_seconds key.
        catalog = {"fake-model": _manifest(idle_timeout_seconds=None)}

        sweeper = IdleSweeper(
            director=director,
            catalog_lookup=_catalog_lookup_factory(catalog),
        )

        evicted = sweeper.tick()

        assert evicted == []
        disable_fn.assert_not_called()
        with director.lock:
            assert "fake-model" in director.loaded


# ----------------------------------------------------------------------
# A3.3: defensive against zero / negative timeouts (operator typo)
# ----------------------------------------------------------------------

class TestSkipsModelWithZeroOrNegativeTimeout:
    @pytest.mark.parametrize("bad_timeout", [0, 0.0, -1, -42.5])
    def test_skips_model_with_zero_or_negative_timeout(self, bad_timeout):
        disable_fn = MagicMock()
        director = _director(disable_fn=disable_fn)

        _preload(
            director,
            "fake-model",
            last_touched_at=time.monotonic() - 1000.0,
        )
        catalog = {"fake-model": _manifest(idle_timeout_seconds=bad_timeout)}

        sweeper = IdleSweeper(
            director=director,
            catalog_lookup=_catalog_lookup_factory(catalog),
        )

        evicted = sweeper.tick()

        assert evicted == []
        disable_fn.assert_not_called()


# ----------------------------------------------------------------------
# A3.4: refcount > 0 always wins
# ----------------------------------------------------------------------

class TestSkipsModelWithRefcountPositive:
    def test_skips_model_with_refcount_positive(self):
        disable_fn = MagicMock()
        director = _director(disable_fn=disable_fn)

        _preload(
            director,
            "fake-model",
            refcount=1,
            last_touched_at=time.monotonic() - 10000.0,
        )
        catalog = {"fake-model": _manifest(idle_timeout_seconds=1.0)}

        sweeper = IdleSweeper(
            director=director,
            catalog_lookup=_catalog_lookup_factory(catalog),
        )

        evicted = sweeper.tick()

        assert evicted == []
        disable_fn.assert_not_called()
        with director.lock:
            assert director.loaded["fake-model"].refcount == 1


# ----------------------------------------------------------------------
# A3.5: not yet idle (last_touched < timeout ago)
# ----------------------------------------------------------------------

class TestSkipsModelRecentlyTouched:
    def test_skips_model_recently_touched(self):
        disable_fn = MagicMock()
        director = _director(disable_fn=disable_fn)

        # Touched 1s ago, timeout 60s -> not idle yet.
        _preload(
            director,
            "fake-model",
            last_touched_at=time.monotonic() - 1.0,
        )
        catalog = {"fake-model": _manifest(idle_timeout_seconds=60.0)}

        sweeper = IdleSweeper(
            director=director,
            catalog_lookup=_catalog_lookup_factory(catalog),
        )

        evicted = sweeper.tick()

        assert evicted == []
        disable_fn.assert_not_called()


# ----------------------------------------------------------------------
# A3.6: disable_fn raises -> re-insert load entry
# ----------------------------------------------------------------------

class TestDisableFnFailureReinsertsLoadEntry:
    def test_disable_fn_failure_reinserts_load_entry(self, caplog):
        disable_fn = MagicMock(side_effect=RuntimeError("boom"))
        director = _director(disable_fn=disable_fn)

        original_last_touched = time.monotonic() - 30.0
        original_refcount = 0
        _preload(
            director,
            "fake-model",
            last_touched_at=original_last_touched,
            refcount=original_refcount,
        )
        catalog = {"fake-model": _manifest(idle_timeout_seconds=5.0)}

        sweeper = IdleSweeper(
            director=director,
            catalog_lookup=_catalog_lookup_factory(catalog),
        )

        evicted = sweeper.tick()

        # Nothing reported as evicted; the entry was re-inserted on failure.
        assert evicted == []
        disable_fn.assert_called_once_with("fake-model")

        with director.lock:
            assert "fake-model" in director.loaded
            restored = director.loaded["fake-model"]
            # Must preserve the original last_touched_at + refcount so the
            # entry isn't re-evicted on the next tick or treated specially
            # by LRU ordering.
            assert restored.last_touched_at == original_last_touched
            assert restored.refcount == original_refcount


# ----------------------------------------------------------------------
# A3.7: disable_fn raises on first candidate -> second still processed
# ----------------------------------------------------------------------

class TestDisableFnFailureContinuesToNextCandidate:
    def test_disable_fn_failure_continues_to_next_candidate(self):
        # First call (for "model-a") raises; second (for "model-b") succeeds.
        disable_fn = MagicMock(side_effect=[RuntimeError("a-boom"), None])
        director = _director(disable_fn=disable_fn)

        # Both idle, both eligible.
        _preload(
            director,
            "model-a",
            last_touched_at=time.monotonic() - 100.0,
        )
        _preload(
            director,
            "model-b",
            last_touched_at=time.monotonic() - 200.0,
        )

        catalog = {
            "model-a": _manifest(idle_timeout_seconds=5.0),
            "model-b": _manifest(idle_timeout_seconds=5.0),
        }

        sweeper = IdleSweeper(
            director=director,
            catalog_lookup=_catalog_lookup_factory(catalog),
        )

        evicted = sweeper.tick()

        # Only model-b actually evicted.
        assert evicted == ["model-b"]
        with director.lock:
            assert "model-a" in director.loaded   # re-inserted
            assert "model-b" not in director.loaded
        # disable_fn called once per candidate.
        assert disable_fn.call_count == 2


# ----------------------------------------------------------------------
# A3.8: DecisionLogEntry recorded with reason="idle_timeout:Ns"
# ----------------------------------------------------------------------

class TestDecisionLogEntryRecorded:
    def test_decision_log_entry_recorded(self):
        director = _director()

        _preload(
            director,
            "fake-model",
            memory_gb=2.5,
            last_touched_at=time.monotonic() - 60.0,
        )
        catalog = {"fake-model": _manifest(memory_gb=2.5, idle_timeout_seconds=30.0)}

        sweeper = IdleSweeper(
            director=director,
            catalog_lookup=_catalog_lookup_factory(catalog),
        )

        sweeper.tick()

        with director.lock:
            decisions = list(director.recent_decisions)

        assert len(decisions) == 1
        d = decisions[0]
        assert isinstance(d, DecisionLogEntry)
        assert d.action == "evict"
        assert d.model_id == "fake-model"
        assert d.memory_gb == 2.5
        assert d.evicted == ["fake-model"]
        assert d.reason == "idle_timeout:30s"
        assert d.free_before_gb is not None
        assert d.free_after_gb is not None

    def test_decision_log_entry_reason_uses_int_seconds(self):
        """A non-integer idle_timeout_seconds must still render with int()
        seconds in the reason string per the spec example."""
        director = _director()

        _preload(
            director,
            "fake-model",
            last_touched_at=time.monotonic() - 50.0,
        )
        catalog = {"fake-model": _manifest(idle_timeout_seconds=15.7)}

        sweeper = IdleSweeper(
            director=director,
            catalog_lookup=_catalog_lookup_factory(catalog),
        )

        sweeper.tick()

        with director.lock:
            d = director.recent_decisions[-1]
        assert d.reason == "idle_timeout:15s"


# ----------------------------------------------------------------------
# A3.9: catalog lookup raises -> silently skipped
# ----------------------------------------------------------------------

class TestCatalogLookupRaisesSilentlySkips:
    def test_catalog_lookup_raises_silently_skips(self):
        disable_fn = MagicMock()
        director = _director(disable_fn=disable_fn)

        _preload(
            director,
            "ghost-model",
            last_touched_at=time.monotonic() - 1000.0,
        )

        def lookup(model_id: str) -> dict:
            raise KeyError(model_id)

        sweeper = IdleSweeper(
            director=director,
            catalog_lookup=lookup,
        )

        # Tick must not raise.
        evicted = sweeper.tick()

        assert evicted == []
        disable_fn.assert_not_called()
        with director.lock:
            assert "ghost-model" in director.loaded


# ----------------------------------------------------------------------
# A3.10: multiple idle candidates evicted in one tick
# ----------------------------------------------------------------------

class TestMultipleCandidatesEvictedInOneTick:
    def test_multiple_candidates_evicted_in_one_tick(self):
        disable_fn = MagicMock()
        director = _director(disable_fn=disable_fn)

        for i in range(3):
            _preload(
                director,
                f"model-{i}",
                last_touched_at=time.monotonic() - (50.0 + i),
            )

        catalog = {
            f"model-{i}": _manifest(idle_timeout_seconds=10.0)
            for i in range(3)
        }

        sweeper = IdleSweeper(
            director=director,
            catalog_lookup=_catalog_lookup_factory(catalog),
        )

        evicted = sweeper.tick()

        assert sorted(evicted) == ["model-0", "model-1", "model-2"]
        assert disable_fn.call_count == 3
        with director.lock:
            assert director.loaded == {}


# ----------------------------------------------------------------------
# A3.11: thread loop calls tick repeatedly
# ----------------------------------------------------------------------

class TestThreadLoop:
    def test_thread_loop_calls_tick_repeatedly(self):
        director = _director()
        catalog: dict[str, dict] = {}

        sweeper = IdleSweeper(
            director=director,
            catalog_lookup=_catalog_lookup_factory(catalog),
            interval_seconds=0.05,
        )

        call_count = {"n": 0}

        original_tick = sweeper.tick

        def counted_tick():
            call_count["n"] += 1
            return original_tick()

        sweeper.tick = counted_tick  # type: ignore[method-assign]

        thread = sweeper.start()
        try:
            # Sleep long enough for several iterations at 0.05s interval.
            time.sleep(0.25)
        finally:
            sweeper.stop()
            thread.join(timeout=2.0)

        assert not thread.is_alive()
        # We expect at least 2 ticks (one immediate + one after a wait()).
        assert call_count["n"] >= 2

    def test_tick_exception_does_not_kill_loop(self, caplog):
        director = _director()

        sweeper = IdleSweeper(
            director=director,
            catalog_lookup=lambda mid: {"capabilities": {}},
            interval_seconds=0.05,
        )

        results = {"calls": 0}

        def flaky_tick():
            results["calls"] += 1
            if results["calls"] == 1:
                raise RuntimeError("first-tick-boom")
            return []

        sweeper.tick = flaky_tick  # type: ignore[method-assign]

        thread = sweeper.start()
        try:
            time.sleep(0.25)
        finally:
            sweeper.stop()
            thread.join(timeout=2.0)

        # Loop survived the first-tick exception and called tick again.
        assert results["calls"] >= 2
        assert not thread.is_alive()


# ----------------------------------------------------------------------
# A3.12: stop event exits thread promptly
# ----------------------------------------------------------------------

class TestStopEventExitsThreadPromptly:
    def test_stop_event_exits_thread_promptly(self):
        director = _director()

        sweeper = IdleSweeper(
            director=director,
            catalog_lookup=lambda mid: {"capabilities": {}},
            interval_seconds=10.0,  # would block 10s if wait() didn't honor stop
        )

        thread = sweeper.start()
        # Brief delay so the loop is parked in wait().
        time.sleep(0.05)
        start_time = time.monotonic()
        sweeper.stop()
        thread.join(timeout=2.0)
        elapsed = time.monotonic() - start_time

        assert not thread.is_alive()
        # Should exit well before the 10s interval would naturally fire.
        assert elapsed < 1.0

    def test_external_stop_event_can_be_shared(self):
        """Constructor accepts an external stop_event so the supervisor
        can share its existing state.stop_event with the sweeper."""
        director = _director()
        external_event = threading.Event()

        sweeper = IdleSweeper(
            director=director,
            catalog_lookup=lambda mid: {"capabilities": {}},
            interval_seconds=10.0,
            stop_event=external_event,
        )

        thread = sweeper.start()
        time.sleep(0.05)
        # Setting the external event must stop the thread.
        external_event.set()
        thread.join(timeout=2.0)

        assert not thread.is_alive()


# ----------------------------------------------------------------------
# L8: re-check last_touched_at (not just refcount) under the lock
# ----------------------------------------------------------------------

class TestReChecksLastTouchedAtUnderLock:
    def test_skips_candidate_touched_during_snapshot_to_lock_window(self):
        """L8 (TOCTOU): tick() decides a model is idle from its SNAPSHOT
        last_touched_at, then _evict_candidate re-checks under the lock. If
        a request arrived AND completed in that window, release() bumps the
        live entry's last_touched_at and drops refcount back to 0 -- so the
        refcount-only re-check passes and the just-used model is evicted,
        forcing one spurious cold reload. The under-lock re-check must
        revalidate freshness against the LIVE entry, not just refcount.
        """
        disable_fn = MagicMock()
        director = _director(disable_fn=disable_fn)

        # Live entry: refcount 0 but JUST touched (served a request during
        # the snapshot->lock window, already released).
        live = _preload(
            director,
            "fake-model",
            refcount=0,
            last_touched_at=time.monotonic(),
        )
        catalog = {"fake-model": _manifest(idle_timeout_seconds=10.0)}
        sweeper = IdleSweeper(
            director=director,
            catalog_lookup=_catalog_lookup_factory(catalog),
        )

        # Stale snapshot the sweeper filtered on: looked idle (touched 15s
        # ago) at snapshot time. Drive _evict_candidate directly with it.
        stale_candidate = LoadEntry(
            model_id="fake-model",
            worker_port=live.worker_port,
            memory_gb=live.memory_gb,
            refcount=0,
            last_touched_at=time.monotonic() - 15.0,
            loaded_at=live.loaded_at,
        )

        result = sweeper._evict_candidate(stale_candidate, 10.0)

        assert result is None, "freshly-touched model must not be idle-evicted"
        disable_fn.assert_not_called()
        with director.lock:
            assert "fake-model" in director.loaded

    def test_still_evicts_when_live_entry_remains_idle(self):
        """Guard the fix doesn't over-correct: a candidate whose LIVE entry
        is still past the idle timeout is evicted normally."""
        disable_fn = MagicMock()
        director = _director(disable_fn=disable_fn)
        live = _preload(
            director,
            "fake-model",
            refcount=0,
            last_touched_at=time.monotonic() - 30.0,
        )
        catalog = {"fake-model": _manifest(idle_timeout_seconds=10.0)}
        sweeper = IdleSweeper(
            director=director,
            catalog_lookup=_catalog_lookup_factory(catalog),
        )
        result = sweeper._evict_candidate(live, 10.0)
        assert result == "fake-model"
        disable_fn.assert_called_once_with("fake-model")
        with director.lock:
            assert "fake-model" not in director.loaded


# ----------------------------------------------------------------------
# Global default idle-timeout (MUSE_DEFAULT_IDLE_TIMEOUT_SECONDS): applied
# to models that do NOT declare their own capabilities.idle_timeout_seconds.
# ----------------------------------------------------------------------

class TestGlobalDefaultIdleTimeout:
    def test_global_default_applies_when_model_declares_none(self):
        """A model with no per-model idle_timeout is idle-evicted using the
        injected global default."""
        disable_fn = MagicMock()
        director = _director(disable_fn=disable_fn)
        _preload(director, "fake-model", last_touched_at=time.monotonic() - 15.0)
        catalog = {"fake-model": _manifest(idle_timeout_seconds=None)}

        sweeper = IdleSweeper(
            director=director,
            catalog_lookup=_catalog_lookup_factory(catalog),
            default_idle_timeout_seconds=10.0,
        )
        assert sweeper.tick() == ["fake-model"]
        disable_fn.assert_called_once_with("fake-model")

    def test_per_model_timeout_overrides_global_default(self):
        """A model's own idle_timeout_seconds takes precedence over the
        global default. Here per-model=100s, global=1s, idle 15s -> NOT
        evicted (per-model 100 > 15), proving the per-model value wins."""
        disable_fn = MagicMock()
        director = _director(disable_fn=disable_fn)
        _preload(director, "fake-model", last_touched_at=time.monotonic() - 15.0)
        catalog = {"fake-model": _manifest(idle_timeout_seconds=100.0)}

        sweeper = IdleSweeper(
            director=director,
            catalog_lookup=_catalog_lookup_factory(catalog),
            default_idle_timeout_seconds=1.0,
        )
        assert sweeper.tick() == []
        disable_fn.assert_not_called()

    def test_no_default_and_no_per_model_never_evicts(self):
        """Current behavior preserved: no per-model timeout and no global
        default -> the model is never idle-evicted."""
        disable_fn = MagicMock()
        director = _director(disable_fn=disable_fn)
        _preload(director, "fake-model", last_touched_at=time.monotonic() - 999.0)
        catalog = {"fake-model": _manifest(idle_timeout_seconds=None)}

        sweeper = IdleSweeper(
            director=director,
            catalog_lookup=_catalog_lookup_factory(catalog),
            default_idle_timeout_seconds=None,
        )
        assert sweeper.tick() == []
        disable_fn.assert_not_called()

    def test_nonpositive_global_default_is_off(self):
        """A global default of 0 (or negative) is treated as 'off', matching
        the per-model <=0 defensive skip."""
        director = _director()
        _preload(director, "fake-model", last_touched_at=time.monotonic() - 999.0)
        catalog = {"fake-model": _manifest(idle_timeout_seconds=None)}
        sweeper = IdleSweeper(
            director=director,
            catalog_lookup=_catalog_lookup_factory(catalog),
            default_idle_timeout_seconds=0.0,
        )
        assert sweeper.tick() == []


# ----------------------------------------------------------------------
# Idle-sweep evictions are recorded as model_evict telemetry
# ----------------------------------------------------------------------

@pytest.fixture
def capture_records(monkeypatch):
    """Capture `record(...)` calls made by the director's eviction settle."""
    calls: list[tuple[str, dict]] = []

    def fake_record(event_type, **kwargs):
        calls.append((event_type, kwargs))

    monkeypatch.setattr("muse.cli_impl.load_director.record", fake_record)
    return calls


class TestIdleEvictionTelemetry:
    def _sweeper(self, director: LoadDirector) -> IdleSweeper:
        catalog = {"fake-model": _manifest(memory_gb=2.5, idle_timeout_seconds=30.0)}
        return IdleSweeper(
            director=director,
            catalog_lookup=_catalog_lookup_factory(catalog),
        )

    def test_idle_eviction_records_model_evict_event(self, capture_records):
        director = _director()
        _preload(
            director, "fake-model", memory_gb=2.5,
            last_touched_at=time.monotonic() - 60.0,
        )

        assert self._sweeper(director).tick() == ["fake-model"]

        evicts = [kw for t, kw in capture_records if t == "model_evict"]
        assert evicts == [{
            "model_id": "fake-model",
            "pool": "cpu",
            "gb": 2.5,
            "reason": "idle_timeout:30s",
            "request_id": None,
        }]

    def test_failed_idle_eviction_records_no_event(self, capture_records):
        director = _director(disable_fn=MagicMock(side_effect=RuntimeError("stuck")))
        entry = _preload(
            director, "fake-model", memory_gb=2.5,
            last_touched_at=time.monotonic() - 60.0,
        )

        assert self._sweeper(director).tick() == []

        assert [t for t, _ in capture_records if t == "model_evict"] == []
        assert director.loaded["fake-model"] is entry
        assert "fake-model" not in director._evicting
        failure = director.recent_decisions[-1]
        assert failure.reason.startswith("disable_fn_raised")
        assert failure.evicted == []

    def test_raising_recorder_never_breaks_idle_eviction(self, monkeypatch):
        def boom(*_args, **_kwargs):
            raise RuntimeError("telemetry down")

        monkeypatch.setattr("muse.cli_impl.load_director.record", boom)
        director = _director()
        _preload(
            director, "fake-model", memory_gb=2.5,
            last_touched_at=time.monotonic() - 60.0,
        )

        assert self._sweeper(director).tick() == ["fake-model"]
        assert "fake-model" not in director.loaded
        assert "fake-model" not in director._evicting


def test_sweeper_skips_catalog_reads_for_active_models():
    director = _director()
    _preload(director, "busy", refcount=1)
    lookup = MagicMock()
    assert IdleSweeper(director=director, catalog_lookup=lookup).tick() == []
    lookup.assert_not_called()


def test_idle_and_oom_eviction_skip_busy_sibling_on_another_pool():
    director = _director()
    active = _preload(director, "cpu", worker_port=9001, refcount=1)
    active.pool = "cpu"
    oldest = _preload(director, "old", worker_port=9001, last_touched_at=1.0)
    oldest.pool = "cuda"
    newer = _preload(director, "new", worker_port=9002, last_touched_at=2.0)
    newer.pool = "cuda"
    assert director.begin_idle_eviction(
        "old", expected_entry=oldest, idle_before=3.0, reason="idle",
    ) is None
    assert director.evict_one_idle_sibling("cpu") == "new"
    director.release("cpu")
    assert director.evict_one_idle_sibling("cpu") == "old"


# ----------------------------------------------------------------------
# release_idle: unload every idle model now (POST /v1/admin/models/release-idle)
# ----------------------------------------------------------------------


class TestReleaseIdle:
    def _sweeper(self, director: LoadDirector) -> IdleSweeper:
        # A per-model timeout far in the future: release_idle must ignore it.
        return IdleSweeper(
            director=director,
            catalog_lookup=lambda mid: _manifest(idle_timeout_seconds=1e9),
        )

    def test_releases_idle_models_regardless_of_timeout(self):
        disable_fn = MagicMock()
        director = _director(disable_fn=disable_fn)
        _preload(director, "a", worker_port=9001)
        _preload(director, "b", worker_port=9002)

        released, skipped = self._sweeper(director).release_idle()

        assert released == ["a", "b"]
        assert skipped == []
        assert director.loaded == {}
        assert sorted(c.args[0] for c in disable_fn.call_args_list) == ["a", "b"]

    def test_in_use_and_colocated_models_are_untouched(self):
        disable_fn = MagicMock()
        director = _director(disable_fn=disable_fn)
        _preload(director, "busy", refcount=1, worker_port=9001)
        _preload(director, "sibling", worker_port=9001)  # same worker as busy
        _preload(director, "idle", worker_port=9002)

        released, skipped = self._sweeper(director).release_idle()

        assert released == ["idle"]
        assert dict(skipped) == {"busy": "in_use", "sibling": "colocated_in_use"}
        assert set(director.loaded) == {"busy", "sibling"}
        disable_fn.assert_called_once_with("idle")

    def test_failed_unload_is_reported_and_accounting_restored(self):
        director = _director(disable_fn=MagicMock(side_effect=RuntimeError("boom")))
        _preload(director, "a")

        released, skipped = self._sweeper(director).release_idle()

        assert released == []
        assert skipped == [("a", "busy")]
        assert "a" in director.loaded

    def test_nothing_loaded(self):
        assert self._sweeper(_director()).release_idle() == ([], [])
