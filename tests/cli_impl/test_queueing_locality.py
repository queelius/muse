"""Deterministic unit tests for locality-biased CapacityNotifier scheduling."""
from __future__ import annotations

import asyncio
import threading
import time

import pytest

from muse.cli_impl.queueing import (
    CapacityNotifier,
    CapacityWaiter,
    WaiterHandle,
)


class FakeClock:
    """Deterministic monotonic clock for zero-sleep scheduling tests."""

    def __init__(self, start: float = 100.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


class TestCapacityWaiterAndHandleLifecycle:
    def test_capacity_waiter_defaults(self):
        before = time.monotonic()
        w = CapacityWaiter(model_id="m")
        after = time.monotonic()
        assert w.model_id == "m"
        assert w.required_gb is None
        assert w.priority == 0
        assert before <= w.enqueued_at <= after

    async def test_arm_waiter_uses_injected_clock_and_tracks_counts(self):
        clock = FakeClock(50.0)
        n = CapacityNotifier(clock=clock)
        assert n.queued_models() == {}
        assert not n.has_waiters("a")

        with n.arm_waiter("a", required_gb=4.0, priority=2) as h1:
            assert isinstance(h1, WaiterHandle)
            assert h1.model_id == "a"
            assert h1.required_gb == 4.0
            assert h1.priority == 2
            assert h1.enqueued_at == 50.0
            assert not h1.is_woken

            clock.advance(5.0)
            with n.arm_waiter("a", enqueued_at=12.5) as h2:
                assert h2.enqueued_at == 12.5
                assert n.queued_models() == {"a": 2}
                assert n.has_waiters("a")
                assert not n.has_waiters("b")

            # h2 cleaned up by context manager
            assert n.queued_models() == {"a": 1}
            assert n.has_waiters("a")

        # h1 cleaned up by context manager
        assert n.queued_models() == {}
        assert not n.has_waiters("a")

    async def test_async_context_manager_and_idempotent_close(self):
        clock = FakeClock()
        n = CapacityNotifier(clock=clock)
        async with n.arm_waiter("m") as h:
            assert n.queued_models() == {"m": 1}
        assert n.queued_models() == {}
        # Second close is a safe no-op
        h.close()
        assert n.queued_models() == {}

    async def test_wait_on_closed_unwoken_handle_raises(self):
        n = CapacityNotifier(clock=FakeClock())
        h = n.arm_waiter("m")
        h.close()
        with pytest.raises(RuntimeError, match="closed"):
            await h.wait(timeout=0.1)

    async def test_timeout_zero_when_unwoken_fails_fast_and_preserves_registration(self):
        n = CapacityNotifier(clock=FakeClock())
        with n.arm_waiter("m") as h:
            with pytest.raises(asyncio.TimeoutError):
                await h.wait(timeout=0.0)
            # Still registered until closed
            assert n.has_waiters("m")
            n.notify(loaded_models={"m"})
            await h.wait(timeout=0.0)  # already woken -> immediate return
        assert not n.has_waiters("m")


class TestTier0ResidentPreference:
    async def test_resident_waiters_wake_all_without_waking_evictors(self):
        clock = FakeClock(100.0)
        n = CapacityNotifier(clock=clock, starvation_seconds=30.0)
        with (
            n.arm_waiter("resident-a", required_gb=4.0) as ha1,
            n.arm_waiter("resident-a", required_gb=4.0) as ha2,
            n.arm_waiter("resident-b", required_gb=2.0) as hb,
            n.arm_waiter("evictor", required_gb=8.0, priority=10) as he,
        ):
            n.notify(loaded_models={"resident-a", "resident-b"}, free_gb=1.0)
            assert ha1.is_woken and ha2.is_woken and hb.is_woken
            assert not he.is_woken
            assert n.queued_models() == {"evictor": 1}

            await ha1.wait(timeout=0.0)
            await ha2.wait(timeout=0.0)
            await hb.wait(timeout=0.0)

    async def test_resident_suppresses_evictor_when_free_gb_is_none(self):
        clock = FakeClock(100.0)
        n = CapacityNotifier(clock=clock, starvation_seconds=30.0)
        with (
            n.arm_waiter("res") as hr,
            n.arm_waiter("cold", priority=5) as hc1,
            n.arm_waiter("cold", priority=5) as hc2,
        ):
            # loaded_models accepts any Iterable (e.g. a generator)
            n.notify(loaded_models=(m for m in ["res"]), free_gb=None)
            assert hr.is_woken
            assert not hc1.is_woken and not hc2.is_woken
            await hr.wait(timeout=0.0)

    async def test_next_notify_after_resident_drains_wakes_evictor(self):
        clock = FakeClock(100.0)
        n = CapacityNotifier(clock=clock, starvation_seconds=30.0)
        with n.arm_waiter("res") as hr, n.arm_waiter("cold", required_gb=8.0) as hc:
            n.notify(loaded_models={"res"}, free_gb=0.0)
            assert hr.is_woken and not hc.is_woken
            await hr.wait(timeout=0.0)

            # Resident finished; no resident waiters left -> cold now wakes
            n.notify(loaded_models={"res"}, free_gb=0.0)
            assert hc.is_woken
            await hc.wait(timeout=0.0)


class TestTier1CoresidentFit:
    async def test_smaller_models_packed_into_free_gb_without_eviction(self):
        clock = FakeClock(100.0)
        n = CapacityNotifier(clock=clock)
        with (
            n.arm_waiter("big", required_gb=6.0, enqueued_at=90.0) as h_big,
            n.arm_waiter("med", required_gb=4.0, enqueued_at=95.0) as h_med,
            n.arm_waiter("small", required_gb=2.0, enqueued_at=99.0) as h_small,
        ):
            # 6 GB free: small (2) + med (4) == 6 fit together; big (6) stays parked
            n.notify(loaded_models=set(), free_gb=6.0)
            assert h_small.is_woken
            assert h_med.is_woken
            assert not h_big.is_woken
            assert n.queued_models() == {"big": 1}

    async def test_equal_size_prefers_older_waiter(self):
        clock = FakeClock(100.0)
        n = CapacityNotifier(clock=clock)
        with (
            n.arm_waiter("newer", required_gb=4.0, enqueued_at=99.0) as h_new,
            n.arm_waiter("older", required_gb=4.0, enqueued_at=91.0) as h_old,
        ):
            # Only one 4 GB model fits in 5 GB free -> older wins
            n.notify(loaded_models=set(), free_gb=5.0)
            assert h_old.is_woken
            assert not h_new.is_woken

    async def test_multiple_waiters_for_same_model_coalesce_budget(self):
        clock = FakeClock(100.0)
        n = CapacityNotifier(clock=clock)
        with (
            n.arm_waiter("a", required_gb=3.0) as ha1,
            n.arm_waiter("a", required_gb=3.0) as ha2,
            n.arm_waiter("a", required_gb=3.0) as ha3,
            n.arm_waiter("b", required_gb=3.0) as hb,
        ):
            # 3 waiters for "a" share ONE 3 GB footprint, leaving 3 GB for "b"
            n.notify(loaded_models=set(), free_gb=6.0)
            assert ha1.is_woken and ha2.is_woken and ha3.is_woken
            assert hb.is_woken

    async def test_unknown_required_gb_skipped_in_tier1(self):
        clock = FakeClock(100.0)
        n = CapacityNotifier(clock=clock)
        with (
            n.arm_waiter("unknown", required_gb=None, priority=10) as hu,
            n.arm_waiter("known", required_gb=2.0, priority=0) as hk,
        ):
            n.notify(loaded_models=set(), free_gb=4.0)
            assert hk.is_woken
            assert not hu.is_woken

    async def test_weightless_models_fit_with_zero_free_gb(self):
        clock = FakeClock(100.0)
        n = CapacityNotifier(clock=clock)
        with (
            n.arm_waiter("dsp", required_gb=0.0) as h_dsp,
            n.arm_waiter("pixel", required_gb=0.0) as h_pix,
            n.arm_waiter("heavy", required_gb=8.0) as h_heavy,
        ):
            n.notify(loaded_models=set(), free_gb=0.0)
            assert h_dsp.is_woken and h_pix.is_woken
            assert not h_heavy.is_woken

    async def test_tier0_and_tier1_both_wake_while_tier2_waits(self):
        clock = FakeClock(100.0)
        n = CapacityNotifier(clock=clock, starvation_seconds=30.0)
        with (
            n.arm_waiter("resident", required_gb=8.0) as h_res,
            n.arm_waiter("fits", required_gb=2.0) as h_fit,
            n.arm_waiter("too-big", required_gb=6.0) as h_big,
        ):
            n.notify(loaded_models={"resident"}, free_gb=3.0)
            assert h_res.is_woken
            assert h_fit.is_woken
            assert not h_big.is_woken

    async def test_float_rounding_tolerance_admits_exact_sum(self):
        clock = FakeClock(100.0)
        n = CapacityNotifier(clock=clock)
        with (
            n.arm_waiter("a", required_gb=0.1) as ha,
            n.arm_waiter("b", required_gb=0.2) as hb,
        ):
            n.notify(loaded_models=set(), free_gb=0.3)
            assert ha.is_woken and hb.is_woken


class TestTier2LocalityScoringAndAntiStarvation:
    async def test_higher_waiter_count_wins_and_coalesces(self):
        clock = FakeClock(100.0)
        n = CapacityNotifier(clock=clock)
        with (
            n.arm_waiter("popular") as hp1,
            n.arm_waiter("popular") as hp2,
            n.arm_waiter("popular") as hp3,
            n.arm_waiter("solo") as hs,
        ):
            # popular: 3*10 = 30.0, solo: 1*10 = 10.0
            n.notify(loaded_models=set(), free_gb=0.0)
            assert hp1.is_woken and hp2.is_woken and hp3.is_woken
            assert not hs.is_woken

    async def test_priority_boosts_score_with_exact_weight(self):
        clock = FakeClock(100.0)
        n = CapacityNotifier(clock=clock)
        with (
            # count=2, priority=0 -> 20.0
            n.arm_waiter("two-normal") as hn1,
            n.arm_waiter("two-normal") as hn2,
            # count=1, priority=3 -> 10.0 + 15.0 = 25.0
            n.arm_waiter("one-high", priority=3) as hh,
        ):
            n.notify(loaded_models=set(), free_gb=0.0)
            assert hh.is_woken
            assert not hn1.is_woken and not hn2.is_woken

    async def test_aging_boosts_score_before_starvation_threshold(self):
        clock = FakeClock(100.0)
        n = CapacityNotifier(clock=clock, starvation_seconds=30.0)
        with (
            # Enqueued at t=100; at t=122 age=22 -> 10 + 0 + 11 = 21.0
            n.arm_waiter("aged") as h_aged,
        ):
            clock.advance(22.0)
            with (
                # Enqueued at t=122; age=0 -> 20 + 0 + 0 = 20.0
                n.arm_waiter("fresh") as hf1,
                n.arm_waiter("fresh") as hf2,
            ):
                n.notify(loaded_models=set(), free_gb=0.0)
                assert h_aged.is_woken
                assert not hf1.is_woken and not hf2.is_woken

    async def test_tie_break_by_oldest_enqueued_at_then_model_id(self):
        clock = FakeClock(110.0)
        n = CapacityNotifier(clock=clock, starvation_seconds=30.0)
        with (
            # count=1, priority=1, age=0 -> 10 + 5 + 0 = 15.0, enqueued_at=110.0
            n.arm_waiter("alpha", priority=1, enqueued_at=110.0) as ha,
            # count=1, priority=0, age=10 -> 10 + 0 + 5 = 15.0, enqueued_at=100.0
            n.arm_waiter("zeta", priority=0, enqueued_at=100.0) as hz,
        ):
            # Exact score tie (15.0 == 15.0): older enqueued_at ("zeta") wins
            n.notify(loaded_models=set(), free_gb=0.0)
            assert hz.is_woken
            assert not ha.is_woken

        # Exact tie on BOTH score and enqueued_at: lexicographically smallest model_id wins
        with (
            n.arm_waiter("model-b", enqueued_at=110.0) as hb,
            n.arm_waiter("model-a", enqueued_at=110.0) as ha2,
        ):
            n.notify(loaded_models=set(), free_gb=0.0)
            assert ha2.is_woken
            assert not hb.is_woken

    async def test_starved_waiter_beats_higher_score_non_starved(self):
        clock = FakeClock(0.0)
        n = CapacityNotifier(clock=clock, starvation_seconds=30.0)
        with n.arm_waiter("starved", required_gb=8.0) as h_starved:
            clock.advance(30.0)  # exactly at threshold: age == 30.0 >= 30.0
            with (
                n.arm_waiter("burst", required_gb=8.0, priority=10) as hb1,
                n.arm_waiter("burst", required_gb=8.0, priority=10) as hb2,
                n.arm_waiter("burst", required_gb=8.0, priority=10) as hb3,
            ):
                n.notify(loaded_models=set(), free_gb=0.0)
                assert h_starved.is_woken
                assert not hb1.is_woken and not hb2.is_woken and not hb3.is_woken

    async def test_multiple_starved_models_pick_oldest_only(self):
        clock = FakeClock(100.0)
        n = CapacityNotifier(clock=clock, starvation_seconds=30.0)
        with (
            n.arm_waiter("starved-newer", enqueued_at=65.0) as h_new,
            n.arm_waiter("starved-older", enqueued_at=60.0) as h_old1,
            n.arm_waiter("starved-older", enqueued_at=99.0) as h_old2,
        ):
            # Both models are starved; starved-older has oldest enqueued_at (60 < 65).
            # Both waiters for starved-older wake together; starved-newer stays parked.
            n.notify(loaded_models=set(), free_gb=0.0)
            assert h_old1.is_woken and h_old2.is_woken
            assert not h_new.is_woken

    async def test_starved_evictor_breaks_through_continuous_resident_stream(self):
        clock = FakeClock(0.0)
        n = CapacityNotifier(clock=clock, starvation_seconds=30.0)
        with n.arm_waiter("evictor", required_gb=8.0) as h_ev:
            # Before starvation threshold, resident stream suppresses evictor
            clock.advance(29.0)
            with n.arm_waiter("resident", required_gb=4.0) as h_res1:
                n.notify(loaded_models={"resident"}, free_gb=0.0)
                assert h_res1.is_woken
                assert not h_ev.is_woken
                await h_res1.wait(timeout=0.0)

            # Once age >= 30.0, evictor wakes even alongside resident traffic
            clock.advance(1.0)
            with (
                n.arm_waiter("resident", required_gb=4.0) as h_res2,
                n.arm_waiter("other-evictor", required_gb=8.0) as h_other,
            ):
                n.notify(loaded_models={"resident"}, free_gb=0.0)
                assert h_res2.is_woken
                assert h_ev.is_woken
                assert not h_other.is_woken

    async def test_plain_notify_without_state_never_stalls(self):
        clock = FakeClock(100.0)
        n = CapacityNotifier(clock=clock)
        with (
            n.arm_waiter("a") as ha1,
            n.arm_waiter("a") as ha2,
            n.arm_waiter("b") as hb,
        ):
            # Plain notify() picks winning model ("a") by locality score
            n.notify()
            assert ha1.is_woken and ha2.is_woken
            assert not hb.is_woken
            await ha1.wait(timeout=0.0)
            await ha2.wait(timeout=0.0)

            # Next plain notify() wakes remaining model ("b")
            n.notify()
            assert hb.is_woken
            await hb.wait(timeout=0.0)


class TestSafetyInvariants:
    async def test_missed_wakeup_free_same_loop_and_cross_thread(self):
        clock = FakeClock(100.0)
        n = CapacityNotifier(clock=clock)

        # Same-loop: notify BEFORE await wait()
        with n.arm_waiter("m") as h:
            n.notify(loaded_models={"m"})
            await h.wait(timeout=0.0)

        # Cross-thread: notify from worker thread BEFORE await wait()
        with n.arm_waiter("m2") as h2:
            await asyncio.to_thread(n.notify, loaded_models={"m2"})
            await asyncio.wait_for(h2.wait(timeout=1.0), timeout=1.0)

    async def test_closing_unconsumed_woken_waiter_redispatches_to_next_model(self):
        clock = FakeClock(100.0)
        n = CapacityNotifier(clock=clock)
        with n.arm_waiter("winner", priority=5) as hw, n.arm_waiter("runner-up") as hr:
            n.notify(loaded_models=set(), free_gb=0.0)
            assert hw.is_woken and not hr.is_woken

            # Winner closes WITHOUT consuming its wakeup (e.g. cancelled before wait)
            hw.close()
            assert hr.is_woken
            await hr.wait(timeout=0.0)

    async def test_cancelled_task_on_wakeup_tick_redispatches_to_parked_waiter(self):
        """Real asyncio race: task A is woken and cancelled before resuming."""
        clock = FakeClock(100.0)
        n = CapacityNotifier(clock=clock)
        a_parked = asyncio.Event()
        b_parked = asyncio.Event()
        b_woken = asyncio.Event()

        async def waiter_a():
            with n.arm_waiter("a", priority=5) as h:
                a_parked.set()
                await h.wait(timeout=5.0)

        async def waiter_b():
            with n.arm_waiter("b", priority=0) as h:
                b_parked.set()
                await h.wait(timeout=5.0)
                b_woken.set()

        ta = asyncio.create_task(waiter_a())
        tb = asyncio.create_task(waiter_b())
        await a_parked.wait()
        await b_parked.wait()

        # Notify wakes A, then A is cancelled BEFORE it can resume
        n.notify(loaded_models=set(), free_gb=0.0)
        ta.cancel()
        with pytest.raises(asyncio.CancelledError):
            await ta

        # B MUST have been re-dispatched and must not hang
        await asyncio.wait_for(tb, timeout=1.0)
        assert b_woken.is_set()
        assert n.queued_models() == {}

    async def test_multi_waiter_batch_only_redispatches_when_all_unconsumed(self):
        clock = FakeClock(100.0)
        n = CapacityNotifier(clock=clock)
        with (
            n.arm_waiter("a") as ha1,
            n.arm_waiter("a") as ha2,
            n.arm_waiter("b") as hb,
        ):
            n.notify(loaded_models=set(), free_gb=0.0)
            assert ha1.is_woken and ha2.is_woken and not hb.is_woken

            # First waiter of "a" cancels; second is still live -> "b" stays parked
            ha1.close()
            assert not hb.is_woken

            # Second waiter of "a" ALSO closes without consuming -> "b" now wakes!
            ha2.close()
            assert hb.is_woken
            await hb.wait(timeout=0.0)

    async def test_multi_waiter_batch_no_redispatch_if_sibling_consumed(self):
        clock = FakeClock(100.0)
        n = CapacityNotifier(clock=clock)
        with (
            n.arm_waiter("a") as ha1,
            n.arm_waiter("a") as ha2,
            n.arm_waiter("b") as hb,
        ):
            n.notify(loaded_models=set(), free_gb=0.0)
            assert ha1.is_woken and ha2.is_woken and not hb.is_woken

            # ha1 consumes its wakeup; ha2 cancels -> "a" IS proceeding, so "b" stays parked
            await ha1.wait(timeout=0.0)
            ha2.close()
            assert not hb.is_woken
            ha1.close()
            assert not hb.is_woken

    async def test_cancelled_resident_waiter_promotes_suppressed_tier2_waiter(self):
        clock = FakeClock(100.0)
        n = CapacityNotifier(clock=clock, starvation_seconds=30.0)
        with n.arm_waiter("resident") as h_res, n.arm_waiter("cold") as h_cold:
            n.notify(loaded_models={"resident"}, free_gb=0.0)
            assert h_res.is_woken and not h_cold.is_woken

            # Resident cancels before consuming -> re-dispatch promotes "cold"
            h_res.close()
            assert h_cold.is_woken
            await h_cold.wait(timeout=0.0)

    async def test_consumed_wakeup_close_does_not_spuriously_wake_competitor(self):
        clock = FakeClock(100.0)
        n = CapacityNotifier(clock=clock)
        with n.arm_waiter("winner", priority=5) as hw, n.arm_waiter("loser") as hl:
            n.notify(loaded_models=set(), free_gb=0.0)
            assert hw.is_woken and not hl.is_woken
            await hw.wait(timeout=0.0)
            hw.close()
            # Winner consumed its turn -> loser must NOT be woken prematurely
            assert not hl.is_woken

    async def test_legacy_snapshot_and_locality_waiters_coexist(self):
        clock = FakeClock(100.0)
        n = CapacityNotifier(clock=clock)
        ev = n.snapshot()
        with n.arm_waiter("a") as ha:
            await asyncio.to_thread(n.notify, loaded_models={"a"})
            await asyncio.wait_for(ev.wait(), timeout=1.0)
            await asyncio.wait_for(ha.wait(timeout=1.0), timeout=1.0)

    def test_notify_after_loop_closed_is_noop(self):
        n = CapacityNotifier(clock=FakeClock())
        loop = asyncio.new_event_loop()
        try:
            async def arm():
                n.arm_waiter("m")

            loop.run_until_complete(arm())
        finally:
            loop.close()
        # Loop is closed -> notify must not raise
        n.notify(loaded_models={"m"}, free_gb=4.0)

    async def test_queued_models_and_has_waiters_threadsafe_under_churn(self):
        n = CapacityNotifier(clock=FakeClock())
        errors: list[BaseException] = []
        stop = threading.Event()

        def reader() -> None:
            while not stop.is_set():
                try:
                    snap = n.queued_models()
                    assert all(v > 0 for v in snap.values())
                    for i in range(8):
                        n.has_waiters(f"m{i}")
                except BaseException as exc:
                    errors.append(exc)
                    return

        t = threading.Thread(target=reader, daemon=True)
        t.start()
        try:
            for round_idx in range(200):
                handles = [
                    n.arm_waiter(f"m{(round_idx + k) % 8}", required_gb=float(k + 1))
                    for k in range(4)
                ]
                if round_idx % 2 == 0:
                    n.notify(loaded_models={f"m{round_idx % 8}"}, free_gb=3.0)
                for h in handles:
                    h.close()
                if round_idx % 20 == 0:
                    await asyncio.sleep(0)
        finally:
            stop.set()
            t.join(timeout=2.0)

        assert not t.is_alive()
        assert errors == []
        assert n.queued_models() == {}
