"""Tests for the in-memory JobStore."""
from __future__ import annotations

import threading
import time

import pytest

from muse.admin.jobs import (
    JobStore,
    JobStoreFullError,
    get_default_store,
    reset_default_store,
    run_job,
)


class TestJobStore:
    def test_create_assigns_uuid_job_id_and_pending_state(self):
        store = JobStore()
        job = store.create(op="enable", model_id="bark-small")
        assert isinstance(job.job_id, str)
        assert len(job.job_id) == 32  # uuid4 hex
        assert job.op == "enable"
        assert job.model_id == "bark-small"
        assert job.state == "pending"
        assert job.started_at  # iso timestamp present
        assert job.finished_at is None

    def test_get_returns_job_by_id(self):
        store = JobStore()
        job = store.create(op="pull", model_id="m")
        fetched = store.get(job.job_id)
        assert fetched is job

    def test_get_returns_none_for_unknown_id(self):
        store = JobStore()
        assert store.get("nonexistent") is None

    def test_update_running_then_done_sets_finished_at(self):
        store = JobStore()
        job = store.create(op="enable", model_id="m")
        store.update(job.job_id, state="running")
        assert job.state == "running"
        assert job.finished_at is None
        store.update(job.job_id, state="done", result={"worker_port": 9001})
        assert job.state == "done"
        assert job.finished_at is not None
        assert job.result == {"worker_port": 9001}

    def test_update_failed_state_sets_finished_at_and_error(self):
        store = JobStore()
        job = store.create(op="pull", model_id="m")
        store.update(job.job_id, state="failed", error="subprocess crashed")
        assert job.state == "failed"
        assert job.error == "subprocess crashed"
        assert job.finished_at is not None

    def test_update_unknown_id_returns_none(self):
        store = JobStore()
        assert store.update("nope", state="done") is None

    def test_list_recent_returns_newest_first(self):
        store = JobStore()
        a = store.create(op="enable", model_id="a")
        b = store.create(op="enable", model_id="b")
        c = store.create(op="enable", model_id="c")
        listing = [j.job_id for j in store.list_recent()]
        assert listing == [c.job_id, b.job_id, a.job_id]

    def test_list_recent_caps_at_max_jobs(self):
        store = JobStore(max_jobs=3)
        created = []
        for i in range(5):
            job = store.create(op="enable", model_id=f"m{i}")
            store.update(job.job_id, state="done")
            created.append(job)
        listing = store.list_recent()
        # Terminal history is evicted from both the deque and dict.
        assert len(listing) == 3
        assert [job.model_id for job in listing] == ["m4", "m3", "m2"]
        assert store.get(created[0].job_id) is None

    def test_active_jobs_enforce_hard_bound_without_eviction(self):
        store = JobStore(max_jobs=2)
        first = store.create(op="pull", model_id="a")
        second = store.create(op="probe", model_id="b")

        with pytest.raises(JobStoreFullError, match="2 active jobs"):
            store.create(op="enable", model_id="c")

        assert store.get(first.job_id) is first
        assert store.get(second.job_id) is second
        assert len(store.list_recent()) == 2

    def test_terminal_job_with_live_thread_is_not_evicted(self):
        store = JobStore(retention_seconds=0.01, max_jobs=1)
        release = threading.Event()
        job = store.create(op="pull", model_id="a")
        thread = threading.Thread(target=release.wait, daemon=True)
        store.start_thread(job.job_id, thread)
        store.update(job.job_id, state="failed", error="finishing")
        time.sleep(0.02)

        with pytest.raises(JobStoreFullError):
            store.create(op="probe", model_id="b")
        assert store.get(job.job_id) is job

        release.set()
        thread.join(timeout=1.0)
        replacement = store.create(op="probe", model_id="b")
        assert store.get(job.job_id) is None
        assert store.get(replacement.job_id) is replacement

    def test_jobs_expire_after_retention(self):
        """Lazy reap on get/list_recent. Use a near-zero retention to test."""
        store = JobStore(retention_seconds=0.01)
        job = store.create(op="enable", model_id="m")
        store.update(job.job_id, state="done", result={"ok": True})
        time.sleep(0.05)
        # After retention, the job is reaped on next list call.
        assert store.list_recent() == []
        assert store.get(job.job_id) is None

    def test_pending_jobs_never_expire(self):
        """A pending job has finished_at_monotonic = None; reap skips it."""
        store = JobStore(retention_seconds=0.01)
        job = store.create(op="enable", model_id="m")
        time.sleep(0.05)
        assert store.get(job.job_id) is job

    def test_to_dict_excludes_thread_and_monotonic(self):
        store = JobStore()
        job = store.create(op="enable", model_id="m")
        job.thread = threading.Thread(target=lambda: None)
        store.update(job.job_id, state="done", result={"ok": True})
        d = job.to_dict()
        assert "thread" not in d
        assert "finished_at_monotonic" not in d
        assert "process" not in d
        assert "process_pid" not in d
        assert "process_group_id" not in d
        assert "resource_id" not in d
        assert "process_cancel_requested" not in d
        assert "process_lock" not in d
        assert d["state"] == "done"
        assert d["result"] == {"ok": True}
        assert d["job_id"] == job.job_id

    def test_shutdown_joins_threads(self):
        store = JobStore()
        ran = {"n": 0}
        def work():
            time.sleep(0.01)
            ran["n"] += 1
        job = store.create(op="enable", model_id="m")
        t = threading.Thread(target=work, daemon=True)
        job.thread = t
        t.start()
        store.shutdown(timeout=1.0)
        assert ran["n"] == 1

    def test_shutdown_uses_shared_deadline_not_per_thread(self):
        # Three threads that block past the budget. A per-thread timeout would
        # make shutdown take ~3*budget; the shared deadline caps it near
        # 1*budget so a few hung jobs can't stall gateway exit.
        store = JobStore()
        release = threading.Event()
        threads = []
        for i in range(3):
            job = store.create(op="enable", model_id=f"m{i}")
            t = threading.Thread(target=release.wait, daemon=True)
            job.thread = t
            t.start()
            threads.append(t)
        budget = 0.3
        start = time.monotonic()
        store.shutdown(timeout=budget)
        elapsed = time.monotonic() - start
        release.set()  # let the daemon threads exit cleanly
        for t in threads:
            t.join(timeout=1.0)
        # Shared deadline => ~1*budget, not 3*budget. Generous upper bound
        # (budget*2) tolerates scheduler jitter on a loaded CI box.
        assert elapsed < budget * 2, (
            f"shutdown took {elapsed:.2f}s for a {budget}s budget; "
            f"per-thread timeout regression?"
        )



class TestRunJob:
    def test_success_records_log_and_result(self):
        store = JobStore()
        job = store.create(op="pull", model_id="m")

        def body(ctx, *, n):
            ctx.emit("line one\nline two")
            return {"n": n}

        run_job(store, job, body, n=3)
        assert job.state == "done"
        assert job.log_lines == ["line one", "line two"]
        assert job.result == {"n": 3, "returncode": 0}

    def test_nonzero_returncode_fails_the_job(self):
        store = JobStore()
        job = store.create(op="probe", model_id="m")
        run_job(store, job, lambda ctx: {"returncode": 2})
        assert job.state == "failed"
        assert job.error == "exit 2"
        assert job.result == {"returncode": 2}

    def test_exception_fails_with_its_message(self):
        store = JobStore()
        job = store.create(op="enable", model_id="m")

        def body(ctx):
            raise ValueError("bad thing")

        run_job(store, job, body)
        assert job.state == "failed"
        assert job.error == "bad thing"
        assert job.result == {"returncode": 1}

    def test_failed_command_output_lands_in_the_log(self):
        import subprocess

        store = JobStore()
        job = store.create(op="refresh", model_id="m")

        def body(ctx):
            raise subprocess.CalledProcessError(1, ["pip"], output="out tail", stderr="err tail")

        run_job(store, job, body)
        assert job.state == "failed"
        assert "out tail" in job.log_lines and "err tail" in job.log_lines

    def test_only_this_threads_log_records_are_captured(self):
        import logging

        store = JobStore()
        job = store.create(op="pull", model_id="m")
        log = logging.getLogger("muse.test.jobs")
        other = threading.Thread(target=lambda: log.warning("other thread"))

        def body(ctx):
            log.warning("job thread")
            other.start()
            other.join()
            return {}

        run_job(store, job, body)
        assert job.log_lines == ["job thread"]

    def test_log_is_bounded_and_offset_counts_dropped_lines(self, monkeypatch):
        import muse.admin.jobs as jobs

        monkeypatch.setattr(jobs, "_LOG_MAX_LINES", 3)
        store = JobStore()
        job = store.create(op="pull", model_id="m")
        for i in range(5):
            store.append_log(job.job_id, str(i))
        assert job.log_lines == ["2", "3", "4"]
        assert job.log_offset == 2
        assert job.to_dict()["log_offset"] == 2


class TestDefaultStore:
    def test_get_default_store_returns_singleton(self):
        reset_default_store()
        s1 = get_default_store()
        s2 = get_default_store()
        assert s1 is s2

    def test_reset_default_store_creates_new_instance(self):
        reset_default_store()
        s1 = get_default_store()
        reset_default_store()
        s2 = get_default_store()
        assert s1 is not s2


@pytest.fixture(autouse=True)
def _reset_default_store():
    reset_default_store()
    yield
    reset_default_store()
