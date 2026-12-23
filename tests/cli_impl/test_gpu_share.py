"""Muse posts claims, waits behind other programs, and gives idle memory back.

Real claim files, a real director and sweeper; only the card and the workers
are stand-ins. The other programs borrow live process numbers: the test
runner's parent and process 1.
"""
from __future__ import annotations

import asyncio
import os
import shutil
import sys
import threading
import time

import pytest

from muse.admin.operations import OperationError
from muse.cli_impl.gpu_share import GpuShare, build_gpu_share
from muse.cli_impl.idle_sweeper import IdleSweeper
from muse.cli_impl.load_director import LoadDirector, LoadEntry
from muse.cli_impl.queueing import CapacityNotifier
from muse.core import gpu_claims as gc
from muse.core.memory_probe import GpuCard

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="claims need /proc")

CARD = GpuCard(position=0, index=0, name="Card", uuid="GPU-a", total_gb=12.0, pool="cuda")


class Rig:
    def __init__(self, tmp_path):
        self.free, self.processes, self.nvml_works = 12.0, [], True
        self.sizes: dict[str, float] = {}
        self.stopped: list[str] = []
        self.fail_load, self.fail_unload = False, set()
        self.in_use = 0.0  # by muse's own workers, as NVML reports it
        self.on_load = lambda: None
        self.wakes = 0
        self.others = gc.ClaimStore(tmp_path)
        self.notifier = CapacityNotifier()
        self.share = GpuShare(gc.ClaimStore(tmp_path), [CARD], self.read_card)
        self.director = LoadDirector(
            enable_fn=self.share.wrap_enable(self.load), disable_fn=self.share.wrap_disable(self.unload),
            memory_probe=self, gpu_headroom_gb=0.0, gpu_share=self.share, cuda_available_fn=lambda: True)
        self.director._drain_observed_peak_writebacks = lambda: None
        self.director.capacity_listener = self.woken
        self.sweeper = IdleSweeper(director=self.director, catalog_lookup=lambda model: {})
        self.share.attach(self.director, self.sweeper, self.notifier)
        self.share.tick()
        self.wakes = 0

    # the card
    def read_card(self, card):
        if not self.nvml_works:
            return None
        return gc.Card(gpu=card.uuid, total_gb=12.0, headroom_gb=1.0, free_gb=self.free,
                       processes=(*self.processes, *([(os.getpid(), self.in_use)] if self.in_use else [])))

    def gpu_free_gb(self, card=None): return self.free
    def gpu_total_gb(self, card=None): return 12.0
    def cpu_free_gb(self): return 64.0
    def cpu_total_gb(self): return 64.0

    # the workers
    def load(self, model):
        self.on_load()
        if self.fail_load:
            raise RuntimeError("no such weights")
        self.free -= self.sizes[model]
        self.in_use += self.sizes[model]
        return 9000 + len(self.sizes)

    def unload(self, model):
        if model in self.fail_unload:
            raise RuntimeError("the worker does not stop")
        self.stopped.append(model)
        self.free += self.sizes[model]
        self.in_use -= self.sizes[model]

    def woken(self): self.wakes += 1

    # requests
    def acquire(self, model, gb):
        self.sizes[model] = gb
        return self.director.acquire(model, manifest={"capabilities": {"memory_gb": gb, "device": "cuda"}})

    def refused(self, model, gb):
        with pytest.raises(OperationError) as caught:
            self.acquire(model, gb)
        return caught.value

    def idle(self, model, seconds):
        self.director.release(model)
        self.director.loaded[model].last_touched_at = time.monotonic() - seconds

    # other programs
    def other(self, gb=0.0, pid=None, **fields):
        claim = self.others.new(name=fields.pop("name", "job"), gpu="GPU-a", gb=gb, pid=pid or os.getppid(), **fields)
        self.others.write(claim)
        return claim

    def mine(self, state="held"):
        return {c.name: c for c in self.others.live() if c.pid == os.getpid() and c.state == state}


@pytest.fixture
def rig(tmp_path):
    return Rig(tmp_path)


def test_a_load_posts_a_claim_and_an_unload_removes_it(rig):
    rig.on_load = lambda: seen.update(rig.mine())
    seen: dict = {}
    rig.acquire("voice", 3.0)
    claim = seen["muse: voice"]  # posted before the worker started
    assert (claim.gb, claim.rank, claim.gives_way, claim.gpu) == (3.0, 20, "move", "GPU-a")
    assert claim.quiet_since is None
    rig.director.release("voice")
    rig.sweeper.release_idle()
    assert rig.mine() == {}


def test_a_failed_load_leaves_no_claim(rig):
    rig.fail_load = True
    assert rig.refused("voice", 3.0).code == "model_load_failed"
    assert rig.mine() == rig.mine("waiting") == {}


def test_cpu_models_post_nothing(rig):
    rig.sizes["text"] = 0.0
    rig.director.acquire("text", manifest={"capabilities": {"memory_gb": 1.0, "device": "cpu"}})
    rig.share.tick()
    assert rig.mine() == {}


def test_a_claim_says_when_the_model_went_quiet(rig):
    rig.acquire("voice", 3.0)
    rig.share.tick()
    assert rig.mine()["muse: voice"].quiet_since is None
    rig.idle("voice", 42)
    rig.share.tick()
    first = rig.mine()["muse: voice"].quiet_since
    assert time.time() - first == pytest.approx(42, abs=2)
    rig.share.tick()
    assert rig.mine()["muse: voice"].quiet_since == first  # not rewritten for rounding
    assert rig.director.try_acquire_loaded("voice")
    rig.share.tick()
    assert rig.mine()["muse: voice"].quiet_since is None


def test_another_program_counts_before_it_allocates(rig):
    rig.other(9.0, name="job 8f2c")
    rig.share.tick()
    error = rig.refused("voice", 3.0)
    assert error.code == "memory_busy" and error.retryable and "job 8f2c (9.0 GB)" in error.message
    rig.share.tick()
    assert rig.mine("waiting")["muse: voice"].gb == 3.0


def test_a_claim_posted_after_the_decision_wins_and_the_retry_does_not_spin(rig):
    rig.other(9.0)  # not seen yet: no tick
    assert rig.refused("voice", 3.0).code == "memory_busy"
    woken = rig.wakes
    assert woken <= 2 and rig.mine() == {}
    for _ in range(3):
        assert rig.refused("voice", 3.0).code == "memory_busy"
    assert rig.wakes == woken  # refused by the decision itself, which wakes nobody


def test_the_wait_ends_and_keeps_its_place(rig):
    job = rig.other(9.0)
    rig.share.tick()
    rig.refused("voice", 3.0)
    rig.share.tick()
    since = rig.mine("waiting")["muse: voice"].since
    rig.wakes = 0
    rig.others.remove(job)
    rig.share.tick()
    assert rig.wakes >= 1
    rig.acquire("voice", 3.0)
    assert rig.mine("waiting") == {} and rig.mine()["muse: voice"].since == since


def test_an_idle_model_leaves_for_a_job_after_60_quiet_seconds(rig):
    rig.acquire("voice", 3.0)
    rig.other(whole_card=True, state="waiting", rank=30)
    rig.idle("voice", 58)
    rig.share.tick()
    assert rig.stopped == []
    rig.idle("voice", 60)
    rig.share.tick()
    assert rig.stopped == ["voice"] and rig.mine() == {}
    assert rig.director.recent_decisions[-1].reason == "gave_way_to:job"


def test_an_idle_model_stays_when_the_waiter_fits_beside_it(rig):
    rig.acquire("voice", 3.0)
    rig.idle("voice", 500)
    rig.other(6.0, state="waiting", rank=30)
    rig.share.tick()
    assert rig.stopped == []


def test_game_speech_drains_a_busy_model(rig):
    rig.acquire("voice", 8.0)
    rig.other(6.5, name="speech", state="waiting", rank=10)
    rig.share.tick()
    assert rig.stopped == []  # the running request goes on
    assert rig.director.try_acquire_loaded("voice") is None
    assert rig.refused("voice", 8.0).code == "memory_busy"
    rig.director.release("voice")
    rig.share.tick()
    assert rig.stopped == ["voice"]
    assert "speech" in rig.refused("voice", 8.0).message  # and it may not push in
    rig.acquire("small", 4.0)  # but the room speech does not need is usable


def test_draining_stops_when_the_waiter_gives_up(rig):
    rig.acquire("voice", 8.0)
    speech = rig.other(6.5, state="waiting", rank=10)
    rig.share.tick()
    rig.others.remove(speech)
    rig.wakes = 0
    rig.share.tick()
    assert rig.wakes >= 1 and rig.director.try_acquire_loaded("voice")


def test_a_client_that_disconnects_withdraws_the_waiting_claim(rig, monkeypatch):
    rig.other(9.0)
    rig.share.tick()
    clock = [time.monotonic()]
    monkeypatch.setattr("muse.cli_impl.gpu_share.time.monotonic", lambda: clock[0])

    async def client():
        handle = rig.notifier.arm_waiter("voice")
        rig.refused("voice", 3.0)
        clock[0] += 100
        rig.share.tick()
        assert "muse: voice" in rig.mine("waiting")  # still connected
        handle.close()
        rig.share.tick()

    asyncio.run(client())
    assert rig.mine("waiting") == {}


def test_a_wait_without_a_client_ends_after_three_seconds(rig, monkeypatch):
    rig.other(9.0)
    rig.share.tick()
    rig.refused("voice", 3.0)
    rig.share.tick()
    assert "muse: voice" in rig.mine("waiting")
    later = time.monotonic() + 3.1
    monkeypatch.setattr("muse.cli_impl.gpu_share.time.monotonic", lambda: later)
    rig.share.tick()
    assert rig.mine("waiting") == {}


def test_a_failed_card_reading_keeps_the_last_limit_and_unloads_nothing(rig):
    rig.acquire("voice", 8.0)
    rig.idle("voice", 500)
    before = rig.share.limit_gb("cuda")
    rig.nvml_works = False
    rig.other(6.5, state="waiting", rank=10)
    rig.share.tick()
    assert rig.share.limit_gb("cuda") == before and rig.stopped == []
    rig.nvml_works = True
    rig.share.tick()
    assert rig.stopped == ["voice"]


def test_memory_that_becomes_free_wakes_waiters(rig):
    rig.free, rig.processes = 2.0, [(1, None)]  # a program whose use the driver does not report
    rig.share.tick()
    rig.wakes = 0
    rig.share.tick()
    assert rig.wakes == 0
    rig.free = 9.0
    rig.share.tick()
    assert rig.wakes == 1


def test_an_unclaimed_program_is_left_room(rig):
    rig.free, rig.processes = 5.0, [(1, 7.0)]
    rig.share.tick()
    assert rig.share.limit_gb("cuda") == pytest.approx(3.0)
    assert "process 1 without a claim" in rig.share.holders("cuda")


def test_use_by_muse_itself_is_not_someone_elses(rig):
    rig.free, rig.in_use = 5.0, 7.0
    rig.share.tick()
    assert rig.share.limit_gb("cuda") == pytest.approx(11.0) and rig.share.holders("cuda") == ""


def test_loaded_models_without_a_claim_get_one_and_stale_claims_go(rig):
    rig.acquire("voice", 3.0)
    for claim in rig.mine().values():
        rig.others.remove(claim)
    rig.share._claims.clear()
    rig.share.tick()
    assert set(rig.mine()) == {"muse: voice"}
    rig.director.loaded.clear()
    rig.share.tick()
    assert rig.mine() == {}


def test_an_unload_during_an_update_leaves_no_claim_behind(rig):
    rig.acquire("voice", 3.0)
    rig.idle("voice", 5)
    write, unloads = rig.share._store.write, []

    def slow_write(claim):
        thread = threading.Thread(target=rig.sweeper.release_idle)
        unloads.append(thread)
        thread.start()
        thread.join(0.3)  # the unload finishes here, unless it has to wait for us
        write(claim)

    rig.share._store.write = slow_write
    rig.share.tick()
    for thread in unloads:
        thread.join(5)
    assert rig.stopped == ["voice"] and rig.mine() == {}


def test_a_second_model_does_not_spin_behind_another_service(rig):
    """Muse is one program in the queue: in line since its first waiting load."""
    rig.other(3.0)
    rig.acquire("busy", 5.0)
    rig.share.tick()
    assert rig.refused("large", 10.0).code == "memory_busy"
    rig.share.tick()
    rig.other(5.0, pid=1, name="service", state="waiting", rank=20)
    rig.share.tick()
    rig.acquire("small", 1.0)
    assert "muse: small" in rig.mine()


def test_an_old_reading_of_free_memory_does_not_refuse_a_load(rig):
    rig.acquire("first", 9.0)
    rig.director.release("first")
    rig.share.tick()
    rig.nvml_works = False
    rig.sweeper.release_idle()
    rig.acquire("second", 5.0)
    assert set(rig.mine()) == {"muse: second"}


def test_a_card_that_was_never_read_still_loads_models(rig):
    rig.nvml_works, rig.share._views = False, {}
    rig.acquire("voice", 3.0)
    rig.share.tick()
    assert set(rig.mine()) == {"muse: voice"}  # posted as soon as the watcher sees it


@pytest.mark.parametrize("why", ["unload fails", "blocked"])
def test_a_model_that_cannot_unload_does_not_starve_the_waiter(rig, why):
    rig.acquire("bad", 4.0)
    rig.acquire("good", 4.0)
    rig.idle("bad", 900)
    rig.idle("good", 100)
    if why == "blocked":
        rig.director._blocked_models.add("bad")
    else:
        rig.fail_unload.add("bad")
    rig.other(6.0, state="waiting", rank=10)
    rig.share.tick()
    rig.share.tick()
    assert rig.stopped == ["good"]
    assert rig.mine()["muse: bad"].gives_way == "stay"


def test_a_model_that_failed_to_unload_is_tried_again_later(rig, monkeypatch):
    rig.acquire("voice", 8.0)
    rig.idle("voice", 100)
    rig.fail_unload.add("voice")
    rig.other(6.0, state="waiting", rank=10)
    rig.share.tick()
    rig.fail_unload.clear()
    rig.share.tick()
    assert rig.stopped == []
    later = time.monotonic() + 61
    monkeypatch.setattr("muse.cli_impl.gpu_share.time.monotonic", lambda: later)
    rig.share.tick()
    assert rig.stopped == ["voice"]


def test_room_that_came_back_between_two_updates_wakes_the_request(rig):
    job = rig.other(9.0)  # posted and gone again between two ticks
    assert rig.refused("voice", 3.0).code == "memory_busy"
    rig.others.remove(job)
    rig.wakes = 0
    rig.share.tick()
    assert rig.wakes == 1
    rig.share.tick()
    assert rig.wakes == 1  # at most once a second


def test_no_wake_ups_while_there_is_no_room(rig, monkeypatch):
    rig.other(9.0)
    rig.share.tick()
    rig.refused("voice", 3.0)
    rig.wakes = 0
    now = time.monotonic()
    clock = [now]
    monkeypatch.setattr("muse.cli_impl.gpu_share.time.monotonic", lambda: clock[0])
    monkeypatch.setattr("muse.cli_impl.gpu_share.WAIT_GRACE_SECONDS", 1000.0)
    for second in range(1, 6):
        clock[0] = now + 2 * second
        rig.share.tick()
    assert rig.wakes == 0 and "muse: voice" in rig.mine("waiting")


def test_memory_of_an_exiting_worker_does_not_push_out_a_second_model(rig, monkeypatch):
    now = [time.monotonic()]
    rig.acquire("first", 5.0)
    rig.acquire("second", 4.0)
    rig.idle("first", 900)
    rig.idle("second", 800)
    rig.other(6.0, state="waiting", rank=10)
    monkeypatch.setattr("muse.cli_impl.gpu_share.time.monotonic", lambda: now[0])
    unload = rig.unload

    def slow_to_free(model):
        unload(model)
        rig.free -= 5.0  # the process is gone, its memory is not

    rig.director.disable_fn = rig.share.wrap_disable(slow_to_free)
    for _ in range(3):
        rig.share.tick()
        now[0] += 0.5
    assert rig.stopped == ["first"]


def test_a_model_that_got_loaded_another_way_stops_waiting(rig):
    rig.other(9.0)
    rig.share.tick()
    rig.refused("voice", 3.0)
    rig.share.tick()
    now = time.monotonic()
    rig.director.loaded["voice"] = LoadEntry(
        model_id="voice", worker_port=9001, memory_gb=3.0, refcount=1, last_touched_at=now, loaded_at=now, pool="cuda")
    rig.share.tick()
    assert rig.mine("waiting") == {} and set(rig.mine()) == {"muse: voice"}


def test_a_failed_card_reading_does_not_lift_draining(rig):
    rig.acquire("voice", 8.0)
    rig.other(6.5, state="waiting", rank=10)
    rig.share.tick()
    rig.nvml_works = False
    rig.share.tick()
    assert rig.director.try_acquire_loaded("voice") is None


def test_posted_claims_come_back_after_the_directory_is_deleted(rig):
    rig.acquire("voice", 3.0)
    shutil.rmtree(rig.others.directory)
    rig.share.tick()
    assert set(rig.mine()) == {"muse: voice"}


def test_another_programs_memory_is_not_recorded_as_the_models_peak(rig):
    recorded = []
    rig.director.observed_peak = lambda *args, **kwargs: recorded.append(kwargs)
    rig.on_load = lambda: setattr(rig, "free", rig.free - 6.0)  # it allocates while the model loads
    rig.acquire("voice", 0.5)
    assert recorded == []


def test_a_stuck_lock_fails_the_load_instead_of_looping(rig, monkeypatch):
    monkeypatch.setattr(gc, "LOCK_SECONDS", 0.05)
    with rig.others.locked():
        error = rig.refused("voice", 3.0)
    assert (error.code, error.retryable) == ("model_load_failed", False) and "lock" in error.message


def test_close_removes_everything_muse_posted(rig):
    rig.acquire("voice", 3.0)
    job = rig.other(8.5)
    rig.share.tick()
    rig.refused("second", 3.0)
    rig.share.tick()
    rig.share.close()
    assert [c.id for c in rig.others.live()] == [job.id]


def test_rows_for_status(rig):
    rig.acquire("voice", 3.0)
    rig.other(whole_card=True, state="waiting", rank=30)
    rig.idle("voice", 10)
    rig.share.tick()
    held, waiting = rig.share.rows("cuda")
    assert held == {"name": "muse: voice", "muse": True, "gb": 3.0, "whole_card": False, "state": "held", "rank": 20,
                    "gives_way": "move", "quiet_seconds": pytest.approx(10, abs=2)}
    assert (waiting["name"], waiting["muse"], waiting["whole_card"], waiting["quiet_seconds"]) == (
        "job", False, True, None)


def test_status_and_capabilities_count_what_others_hold(rig, tmp_path):
    from types import SimpleNamespace

    from muse.cli_impl.gateway import _build_server_logistics
    from muse.observability.status import capture
    from muse.observability.store import TelemetryStore

    rig.acquire("voice", 3.0)
    rig.other(6.0)
    rig.share.tick()
    state = SimpleNamespace(director=rig.director, workers=[], telemetry_store=TelemetryStore(tmp_path / "t.db"))
    pool = capture(state, dict, recent=0)["pools"]["cuda"]
    assert pool["free_gb"] == 9.0 and pool["loadable_gb"] == pytest.approx(2.0)  # 11 - 6 - 3
    assert [c["name"] for c in pool["claims"]] == ["muse: voice", "job"]
    assert pool["budget_gb"] is None
    out = _build_server_logistics(
        pools={"cuda": rig.director.pool_snapshot("cuda")}, loaded_meta={}, depths=None, in_flight_loads=[])
    assert out.get("vram_loadable_gb", 2.0) == pytest.approx(2.0)
    rig.director.gpu_share = None
    assert "claims" not in capture(state, dict, recent=0)["pools"]["cuda"]


def test_setting_off_builds_no_share(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    assert build_gpu_share([CARD]) is None
    assert list(tmp_path.iterdir()) == []


def test_setting_on(monkeypatch, tmp_path, caplog):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setenv("MUSE_GPU_CLAIMS", "1")
    monkeypatch.setenv("HOME", str(tmp_path))
    assert build_gpu_share([]) is None and "server.gpu_claims" in caplog.text
    monkeypatch.setattr("muse.core.memory_probe.gpu_processes", lambda card: [(1, 2.0)])
    monkeypatch.setattr("muse.core.memory_probe.gpu_free_gb", lambda card: 10.0)
    (tmp_path / ".config").mkdir()
    (tmp_path / ".config" / "gpu-claims.json").write_text('{"cards": {"GPU-a": 2}}')
    share = build_gpu_share([CARD])
    assert share.capacity_gb("cuda") is None  # not read yet: the director uses its own figure
    share._refresh()
    assert (share.capacity_gb("cuda"), share.limit_gb("cuda")) == (10.0, 7.0)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "absent"))
    with pytest.raises(gc.ClaimError, match="XDG_RUNTIME_DIR"):
        build_gpu_share([CARD])
