"""Tests for safe idle auto-reload on git HEAD change."""
from __future__ import annotations

import threading
from types import SimpleNamespace

from muse.cli_impl.auto_reload import (
    IdleAutoReloader,
    is_supervisor_idle,
    read_git_head_sha,
)


def test_read_git_head_sha_loose_detached_and_packed(tmp_path):
    git = tmp_path / ".git"
    (git / "refs" / "heads").mkdir(parents=True)
    sha1 = "a" * 40
    sha2 = "b" * 40
    sha3 = "c" * 40

    # Loose branch ref
    (git / "HEAD").write_text("ref: refs/heads/main\n")
    (git / "refs" / "heads" / "main").write_text(f"{sha1}\n")
    assert read_git_head_sha(tmp_path) == sha1

    # Detached HEAD
    (git / "HEAD").write_text(f"{sha2}\n")
    assert read_git_head_sha(tmp_path) == sha2

    # Packed ref fallback
    (git / "HEAD").write_text("ref: refs/heads/release\n")
    (git / "packed-refs").write_text(f"# comment\n{sha3} refs/heads/release\n")
    assert read_git_head_sha(tmp_path) == sha3


def test_is_supervisor_idle_checks_refcounts_inflight_and_jobs():
    from muse.admin.jobs import JobStore

    lock = threading.Lock()
    state = SimpleNamespace(
        director=SimpleNamespace(
            lock=lock,
            in_flight_loads={},
            loaded={"m1": SimpleNamespace(refcount=0)},
        ),
        job_store=JobStore(),
    )
    assert is_supervisor_idle(state) is True

    # Active inference refcount -> busy
    state.director.loaded["m1"].refcount = 1
    assert is_supervisor_idle(state) is False
    state.director.loaded["m1"].refcount = 0

    # In-flight cold load -> busy
    state.director.in_flight_loads["m2"] = object()
    assert is_supervisor_idle(state) is False
    state.director.in_flight_loads.clear()

    # Running admin job -> busy
    job = state.job_store.create(op="pull", model_id="m2")
    assert is_supervisor_idle(state) is False
    state.job_store.update(job.job_id, state="done")
    assert is_supervisor_idle(state) is True


def test_auto_reloader_waits_for_idle_and_quiet_checks(tmp_path):
    sha = ["1" * 40]
    idle = [False]
    triggered: list[bool] = []
    state = SimpleNamespace(reload_requested=False)

    reloader = IdleAutoReloader(
        state=state,
        stop_event=threading.Event(),
        repo_root=tmp_path,
        interval_seconds=1.0,
        quiet_checks=2,
        read_sha=lambda _p: sha[0],
        is_idle=lambda _s: idle[0],
        trigger_shutdown=lambda: triggered.append(True),
    )

    # Same SHA -> no reload
    assert reloader.tick() is False
    assert not triggered

    # New SHA while busy -> wait
    sha[0] = "2" * 40
    assert reloader.tick() is False
    assert not triggered

    # Idle for 1 check -> needs 2 consecutive quiet checks
    idle[0] = True
    assert reloader.tick() is False
    assert not triggered

    # Busy briefly resets quiet counter
    idle[0] = False
    assert reloader.tick() is False

    # Two consecutive idle checks -> triggers graceful reload!
    idle[0] = True
    assert reloader.tick() is False
    assert reloader.tick() is True
    assert state.reload_requested is True
    assert triggered == [True]
