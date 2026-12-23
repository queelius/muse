"""`gpu-claim` as real processes, with a stand-in for nvidia-smi."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from muse.core import gpu_claims as gc

SCRIPT = Path(gc.__file__)

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="claims need /proc")
SMI = """#!/bin/sh
case "$1" in
  --query-gpu=*) cat "$FAKE_SMI/cards" ;;
  *) cat "$FAKE_SMI/apps" ;;
esac
"""
SHOW = "import os; print(os.getpid(), os.environ['CUDA_VISIBLE_DEVICES'], flush=True); input()"


class Machine:
    def __init__(self, tmp_path: Path):
        self.root = tmp_path
        (tmp_path / "bin").mkdir()
        (tmp_path / "run").mkdir()
        smi = tmp_path / "bin" / "nvidia-smi"
        smi.write_text(SMI)
        smi.chmod(0o755)
        self.cards("GPU-a, 0, Card A, 12288, 12288")
        (tmp_path / "apps").write_text("")
        self.env = os.environ | {
            "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}", "FAKE_SMI": str(tmp_path),
            "XDG_RUNTIME_DIR": str(tmp_path / "run"), "HOME": str(tmp_path),
        }
        self.started: list[subprocess.Popen] = []

    def cards(self, *lines):
        (self.root / "cards").write_text("\n".join(lines) + "\n")

    def start(self, *args, code=SHOW):
        child = subprocess.Popen(
            [sys.executable, str(SCRIPT), "run", *args, "--", sys.executable, "-c", code],
            env=self.env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.started.append(child)
        return child

    def call(self, *args):
        return subprocess.run([sys.executable, str(SCRIPT), *args], env=self.env,
                              capture_output=True, text=True, timeout=30)

    def claims(self):
        return gc.ClaimStore(self.root / "run" / "gpu-claims").live()

    def until(self, check):
        deadline = time.monotonic() + 15
        while not (found := check()):
            assert time.monotonic() < deadline, "timed out"
            time.sleep(0.02)
        return found


@pytest.fixture
def machine(tmp_path):
    machine = Machine(tmp_path)
    yield machine
    for child in machine.started:
        child.kill()
        child.communicate()


def test_run_becomes_the_command(machine):
    child = machine.start("--gb", "6", "--name", "job one")
    pid, card = child.stdout.readline().split()
    (claim,) = machine.claims()
    assert int(pid) == child.pid == claim.pid
    assert card == claim.gpu == "GPU-a"
    assert (claim.name, claim.gb, claim.state, claim.rank, claim.gives_way) == ("job one", 6, "held", 30, "stay")


def test_run_waits_says_for_whom_and_starts_after_a_kill(machine):
    first = machine.start("--gb", "8", "--name", "first")
    first.stdout.readline()
    second = machine.start("--gb", "6")
    assert "waiting for Card A: first (8.0 GB)" in second.stderr.readline()
    first.send_signal(signal.SIGKILL)  # and not reaped: a zombie holds nothing
    began = time.monotonic()
    assert int(second.stdout.readline().split()[0]) == second.pid
    assert time.monotonic() - began < 5


def test_a_waiting_run_moves_to_a_card_that_becomes_free(machine):
    machine.cards("GPU-a, 0, Card A, 12288, 12288", "GPU-b, 1, Card B, 11264, 11264")
    on_a, on_b = machine.start("--gb", "9"), None
    on_a.stdout.readline()
    on_b = machine.start("--gb", "9")
    assert on_b.stdout.readline().split()[1] == "GPU-b"
    third = machine.start("--gb", "9")
    assert "waiting for Card A" in third.stderr.readline()
    on_b.kill()
    assert third.stdout.readline().split()[1] == "GPU-b"


def test_run_waits_on_the_card_whose_holder_can_leave(machine):
    machine.cards("GPU-a, 0, Card A, 12288, 12288", "GPU-b, 1, Card B, 11264, 11264")
    machine.start("--gb", "9", "--gpu", "0").stdout.readline()
    machine.start("--gb", "9", "--gpu", "1", "--gives-way", "move").stdout.readline()
    assert "waiting for Card B" in machine.start("--gb", "6").stderr.readline()


def test_a_failed_nvidia_smi_does_not_end_a_wait(machine):
    first = machine.start("--gb", "8")
    first.stdout.readline()
    second = machine.start("--gb", "6")
    second.stderr.readline()
    smi = machine.root / "bin" / "nvidia-smi"
    smi.write_text("#!/bin/sh\necho 'driver busy'; exit 9\n")
    assert "nvidia-smi failed: driver busy; trying again" in second.stderr.readline()
    smi.write_text(SMI)
    first.kill()
    assert second.stdout.readline().split()[1] == "GPU-a"


def test_the_command_starts_with_default_signals(machine):
    result = machine.call("run", "--gb", "1", "--", "grep", "SigIgn", "/proc/self/status")
    assert int(result.stdout.split()[1], 16) == 0


def test_run_timeout_runs_nothing_and_leaves_nothing(machine):
    machine.start("--gb", "8").stdout.readline()
    late = machine.start("--gb", "6", "--timeout", "0.3")
    out, _ = late.communicate(timeout=15)
    assert (late.returncode, out) == (75, "")
    assert len(machine.claims()) == 1


def test_interrupt_while_waiting_leaves_no_claim(machine):
    machine.start("--gb", "8").stdout.readline()
    waiting = machine.start("--gb", "6")
    waiting.stderr.readline()
    assert len(machine.claims()) == 2
    waiting.send_signal(signal.SIGINT)
    waiting.communicate(timeout=15)
    assert waiting.returncode == 130
    assert len(machine.claims()) == 1


def test_run_refuses_the_impossible(machine):
    result = machine.call("run", "--gb", "11.5", "--", "true")
    assert result.returncode == 2 and "--whole-card" in result.stderr
    assert machine.claims() == []
    assert machine.call("run", "--whole-card", "--", "true").returncode == 0


@pytest.mark.parametrize("args, code, words", [
    (("run", "--gb", "1", "--", "no-such-program"), 127, "cannot run no-such-program"),
    (("run", "--gb", "1", "--gpu", "7", "--", "true"), 1, "no GPU '7'"),
    (("run", "--gb", "1"), 2, "no command given"),
    (("run", "--gb", "nan", "--", "true"), 2, "zero or more"),
])
def test_mistakes_are_named(machine, args, code, words):
    result = machine.call(*args)
    assert result.returncode == code and words in result.stderr
    assert "Traceback" not in result.stderr
    assert machine.claims() == []


def test_list_shows_holders_and_reasons(machine):
    (machine.root / "apps").write_text("GPU-a, 999999999, 512\n")
    machine.start("--gb", "8", "--name", "first").stdout.readline()
    machine.start("--gb", "6", "--name", "second").stderr.readline()
    text = machine.call("list").stdout
    assert "0 Card A  12.0 of 12.0 GB free  GPU-a" in text
    assert "first  8.0 GB  rank 30  holds for" in text
    assert "second  6.0 GB  rank 30  waits for" in text and "blocked by work that stays" in text
    assert "process 999999999 without a claim" in text
    (card,) = json.loads(machine.call("list", "--json").stdout)
    assert [c["name"] for c in card["claims"]] == ["first", "second"]


def test_no_nvidia_smi_is_one_clear_line(machine):
    (machine.root / "bin" / "nvidia-smi").write_text("#!/bin/sh\necho 'no driver'; exit 9\n")
    result = machine.call("list")
    assert result.returncode == 1
    assert result.stderr == "gpu-claim: nvidia-smi failed: no driver\n"
