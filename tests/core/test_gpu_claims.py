"""Claim files and the sharing rules (docs/CONFIG.md, "Sharing the machine")."""
from __future__ import annotations

import ast
import errno
import json
import multiprocessing
import os
import shutil
import stat
import subprocess
import sys
from dataclasses import fields
from pathlib import Path

import pytest

from muse.core import gpu_claims as gc

SHARED = json.loads((Path(__file__).parent / "gpu_claims_cases.json").read_text())

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="claims need /proc")


@pytest.mark.parametrize("case", SHARED["cases"], ids=lambda c: c["name"])
def test_shared_rules(case):
    parents = case.get("parents", {})
    me = gc.Claim(**case["me"])
    card = gc.Card(**SHARED["card"], free_gb=case.get("free_gb"), processes=tuple(map(tuple, case.get("processes", ()))))
    view = gc.card_view(
        card, [gc.Claim(**c) for c in case.get("claims", ())],
        parents=lambda pid: parents.get(str(pid), [pid]), known=(me.owner,),
    )
    if "limit_gb" in case:
        assert gc.limit_gb(view, me) == pytest.approx(case["limit_gb"])
    if "decide" in case:
        assert gc.decide(view, me) == case["decide"]
    if "leaving" in case:
        leaving = gc.leaving(view, me.owner, SHARED["now"])
        assert {mine: waiter.id for mine, waiter in leaving.items()} == case["leaving"]


def test_holders_names_only_what_is_ahead():
    def claim(pid, name, **fields):
        return gc.Claim(name=name, pid=pid, pid_start=1, gpu="G", gb=2, id=f"{pid}-1-1", since=pid, **fields)

    claims = [claim(1, "holder"), claim(2, "speech", rank=10, state="waiting"),
              claim(3, "me", rank=20, state="waiting"), claim(4, "later", rank=30, state="waiting")]
    view = gc.card_view(
        gc.Card(gpu="G", total_gb=12, headroom_gb=1, processes=((9, 1.0),)), claims, parents=lambda pid: [pid])
    assert gc.holders(view, claims[2]) == [
        "holder (2.0 GB)", "process 9 without a claim", "speech (waiting for 2.0 GB)"]


def test_only_the_standard_library_is_imported():
    tree = ast.parse(Path(gc.__file__).read_text())
    names = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    names |= {(n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert names <= set(sys.stdlib_module_names)


CARD = gc.Card(gpu="G", total_gb=12, headroom_gb=1)


@pytest.fixture
def store(tmp_path):
    return gc.ClaimStore(tmp_path / "claims")


def test_a_claim_round_trips(store):
    claim = store.new(name="x", gpu="G", gb=2.5, rank=20, gives_way="move", quiet_since=5.0)
    store.write(claim)
    assert store.live() == [claim]
    store.remove(claim)
    store.remove(claim)  # already gone is fine
    assert store.live() == []


def test_a_claim_ends_with_its_process(store):
    child = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE)
    store.write(store.new(name="x", gpu="G", gb=1, pid=child.pid))
    assert len(store.live()) == 1
    child.kill()
    os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT)  # dead, not yet reaped
    assert store.live() == []
    child.wait()
    assert store.live() == []


def test_a_reused_process_number_is_not_the_owner(tmp_path):
    gc.ClaimStore(tmp_path, start_of=lambda pid: 1).write(
        gc.Claim(name="x", pid=7, pid_start=1, gpu="G", gb=1, id="7-1-1"))
    assert gc.ClaimStore(tmp_path, start_of=lambda pid: 2).live() == []


def test_take_deletes_void_files_and_live_does_not(tmp_path):
    store = gc.ClaimStore(tmp_path)
    old = gc.Claim(name="x", pid=2**22 + 1, pid_start=1, gpu="G", gb=9, id=f"{2**22 + 1}-1-1")
    store.write(old)
    assert store.live() == [] and (tmp_path / f"{old.id}.json").exists()
    assert store.take(store.new(name="y", gpu="G", gb=9), CARD)[0] == "take"
    assert not (tmp_path / f"{old.id}.json").exists()


@pytest.mark.parametrize("change", [
    {"protocol": 2}, {"gb": "x"}, {"gb": float("nan")}, {"gb": -1}, {"gb": 10**400}, {"rank": None}, {"state": "odd"},
    {"pid": 1}, {"pid": "("}, {"pid_start": None}, {"gpu": 3}, {"since": "now"}, {"quiet_since": "now"}, {"whole_card": "yes"}, {"name": None},
])
def test_a_file_with_a_bad_value_is_ignored(store, change):
    good = store.new(name="good", gpu="G", gb=1)
    bad = store.new(name="bad", gpu="G", gb=1)
    store.write(good)
    store.write(bad)
    path = store.directory / f"{bad.id}.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | change))
    assert store.live() == [good]


def test_files_that_are_not_claims_are_ignored(store):
    good = store.new(name="good", gpu="G", gb=1)
    store.write(good)
    (store.directory / f"{os.getpid()}-1-77.json").write_text("{")
    (store.directory / f"{os.getpid()}-1-78.json").write_text("[]")
    (store.directory / f"{os.getpid()}-1-79.json").write_bytes(b"\xff\xfe")
    (store.directory / "notes.json").write_text("{}")
    (store.directory / "folder.json").mkdir()
    assert store.live() == [good]


def test_unknown_fields_and_ways_are_tolerated(store):
    claim = store.new(name="new", gpu="G", gb=1, gives_way="park")
    store.write(claim)
    path = store.directory / f"{claim.id}.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"note": "hello"}))
    assert store.live() == [claim]


def _race(directory, start, results):
    store = gc.ClaimStore(directory)
    me = store.new(name="racer", gpu="G", gb=6)
    start.wait()
    results.put(store.take(me, CARD)[0])
    start.wait()  # keep the winner alive until everyone has tried


def test_two_takers_cannot_both_win(tmp_path):
    ctx = multiprocessing.get_context("fork")
    start, results = ctx.Barrier(8), ctx.Queue()
    racers = [ctx.Process(target=_race, args=(tmp_path, start, results)) for _ in range(8)]
    for racer in racers:
        racer.start()
    answers = [results.get(timeout=30) for _ in racers]
    for racer in racers:
        racer.join(30)
    assert sorted(answers) == ["take"] + ["wait"] * 7


def test_a_waiting_claim_becomes_held_in_place(store):
    me = store.new(name="me", gpu="G", gb=6)
    parent = store.new(name="parent", gpu="G", gb=9, pid=os.getppid())
    store.write(parent)
    assert store.take(me, CARD)[0] == "wait"
    assert [c.state for c in store.live() if c.id == me.id] == ["waiting"]
    store.remove(parent)
    assert store.take(me, CARD)[0] == "take"
    (held,) = store.live()
    assert (held.id, held.since, held.state) == (me.id, me.since, "held")


def test_memory_that_is_not_free_yet_makes_a_taker_wait(store):
    me = store.new(name="me", gpu="G", gb=6)
    lingering = gc.Card(gpu="G", total_gb=12, headroom_gb=1, free_gb=2)
    assert store.take(me, lingering)[0] == "wait"


def test_an_impossible_claim_writes_nothing(store):
    assert store.take(store.new(name="me", gpu="G", gb=11.5), CARD)[0] == "refuse"
    assert store.live() == []


def test_a_stuck_lock_is_an_error_and_not_a_hang(store, monkeypatch):
    monkeypatch.setattr(gc, "LOCK_SECONDS", 0.2)
    with gc.ClaimStore(store.directory).locked():
        with pytest.raises(gc.ClaimError, match="lock"):
            store.take(store.new(name="me", gpu="G", gb=1), CARD)


def test_directory_and_files_are_private(store):
    claim = store.new(name="x", gpu="G", gb=1)
    store.write(claim)
    assert stat.S_IMODE(store.directory.stat().st_mode) == 0o700
    assert stat.S_IMODE((store.directory / f"{claim.id}.json").stat().st_mode) == 0o600


def test_runtime_dir_falls_back_to_run_user(monkeypatch, tmp_path):
    (tmp_path / str(os.getuid())).mkdir()
    monkeypatch.setattr(gc, "RUN_USER", str(tmp_path))
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    assert gc.claims_dir() == tmp_path / str(os.getuid()) / "gpu-claims"
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    assert gc.claims_dir() == tmp_path / "gpu-claims"


def test_no_runtime_dir_is_a_clear_error(monkeypatch, tmp_path):
    monkeypatch.setattr(gc, "RUN_USER", str(tmp_path / "absent"))
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    with pytest.raises(gc.ClaimError, match="XDG_RUNTIME_DIR"):
        gc.claims_dir()


def test_process_start_survives_odd_command_names(tmp_path, monkeypatch):
    stat_line = "42 (a) R (b) S 7 " + " ".join(str(n) for n in range(5, 53))
    (tmp_path / "42").mkdir()
    (tmp_path / "42" / "stat").write_text(stat_line)
    monkeypatch.setattr(gc, "PROC", str(tmp_path))
    assert gc.process_start(42) == 22
    assert gc.ancestors(42) == [42, 7]
    assert gc.process_start(43) is None
    assert gc.ancestors(43) == [43]


def test_a_failed_look_at_a_process_does_not_end_its_claim(store, monkeypatch):
    claim = store.new(name="x", gpu="G", gb=1)
    store.write(claim)

    def too_many_files(self, **kwargs):
        raise OSError(errno.EMFILE, "Too many open files")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", too_many_files)
        with pytest.raises(OSError):
            gc.process_start(claim.pid)
    assert store.live() == [claim]


def test_a_deleted_directory_comes_back(store):
    shutil.rmtree(store.directory)
    assert store.live() == []
    assert store.take(store.new(name="x", gpu="G", gb=1), CARD)[0] == "take"
    shutil.rmtree(store.directory)
    store.write(store.new(name="y", gpu="G", gb=1))
    assert [c.name for c in store.live()] == ["y"]


def test_ancestors_of_this_process():
    line = gc.ancestors(os.getpid())
    assert line[:2] == [os.getpid(), os.getppid()]


def test_headroom_file(tmp_path):
    path = tmp_path / "gpu-claims.json"
    assert gc.headroom_for("G", path) == 1.0
    path.write_text('{"headroom_gb": 1.5, "cards": {"G": 2}}')
    assert (gc.headroom_for("G", path), gc.headroom_for("H", path)) == (2.0, 1.5)
    for bad in ("{", "[]", '{"headroom_gb": -1}', '{"cards": {"G": "x"}}', '{"cards": []}'):
        path.write_text(bad)
        with pytest.raises(gc.ClaimError, match="gpu-claims.json"):
            gc.headroom_for("G", path)


def test_stored_fields_match_the_documented_format(store):
    claim = store.new(name="x", gpu="G", gb=1)
    store.write(claim)
    stored = json.loads((store.directory / f"{claim.id}.json").read_text())
    assert set(stored) == {f.name for f in fields(gc.Claim)} - {"id"} | {"protocol"}
