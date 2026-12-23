"""Real `muse serve`, a real worker and `gpu-claim` sharing one simulated card.

The card is a stand-in for NVML and nvidia-smi that reports 12 GB and no
processes, so only the claims can make one program see the other.
"""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest

from muse.core import gpu_claims as gc

pytestmark = [pytest.mark.slow, pytest.mark.skipif(sys.platform != "linux", reason="claims need /proc")]

PYNVML = """
from types import SimpleNamespace as NS
GB = 1024 ** 3
def nvmlInit(): pass
def nvmlShutdown(): pass
def nvmlDeviceGetCount(): return 1
def nvmlDeviceGetHandleByIndex(index): return index
def nvmlDeviceGetName(handle): return "Simulated"
def nvmlDeviceGetUUID(handle): return "GPU-sim"
def nvmlDeviceGetMemoryInfo(handle): return NS(total=12 * GB, free=12 * GB, used=0)
def nvmlDeviceGetComputeRunningProcesses(handle): return []
"""
SMI = """#!/bin/sh
case "$1" in --query-gpu=*) echo "GPU-sim, 0, Simulated, 12288, 12288" ;; esac
"""
SCRIPT = """
from muse.modalities.embedding_text import EmbeddingResult
MANIFEST = {
    "model_id": "tiny", "modality": "embedding/text", "hf_repo": "none/none",
    "capabilities": {"device": "cuda", "memory_gb": 5.0, "dimensions": 2},
}
class Model:
    model_id = "tiny"
    dimensions = 2
    def __init__(self, **kwargs): pass
    def embed(self, input, *, dimensions=None, **kwargs):
        texts = [input] if isinstance(input, str) else input
        return EmbeddingResult([[1.0, 0.0] for _ in texts], 2, "tiny", len(texts))
"""


def _until(check, what, seconds=30.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if (found := check()):
            return found
        time.sleep(0.1)
    pytest.fail(f"timed out: {what}")


@pytest.mark.timeout(150)
def test_muse_waits_for_a_job_and_makes_room_for_speech(tmp_path):
    for folder in ("fake", "bin", "run", "catalog", "models", "weights"):
        (tmp_path / folder).mkdir(mode=0o700)
    (tmp_path / "fake" / "pynvml.py").write_text(PYNVML)
    (tmp_path / "bin" / "nvidia-smi").write_text(SMI)
    (tmp_path / "bin" / "nvidia-smi").chmod(0o755)
    (tmp_path / "models" / "tiny.py").write_text(SCRIPT)
    (tmp_path / "catalog" / "catalog.json").write_text(json.dumps({"tiny": {
        "pulled_at": "2026-01-01T00:00:00Z", "hf_repo": "none/none", "local_dir": str(tmp_path / "weights"),
        "venv_path": sys.prefix, "python_path": sys.executable, "enabled": True,
    }}))
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    source = str(Path(gc.__file__).parents[2])
    env = {k: v for k, v in os.environ.items() if not k.startswith(("MUSE_", "CUDA_"))} | {
        "PYTHONPATH": f"{tmp_path / 'fake'}:{source}", "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}",
        "XDG_RUNTIME_DIR": str(tmp_path / "run"), "HOME": str(tmp_path),
        "MUSE_CATALOG_DIR": str(tmp_path / "catalog"), "MUSE_MODELS_DIR": str(tmp_path / "models"),
        "MUSE_GPU_CLAIMS": "1", "MUSE_TOKEN": "e2e-token-for-a-simulated-card",
    }
    store = gc.ClaimStore(tmp_path / "run" / "gpu-claims")
    log = open(tmp_path / "serve.log", "w")
    started = []

    def start(*command, **kwargs):
        started.append(subprocess.Popen(command, env=env, **kwargs))
        return started[-1]

    def claim_run(*options):
        return start(sys.executable, gc.__file__, "run", *options, "--", "sleep", "120")

    def names(state):
        return {c.name for c in store.live() if c.state == state}

    try:
        job = claim_run("--gb", "9", "--name", "job")
        _until(lambda: names("held") == {"job"}, "the job's claim")
        server = start(sys.executable, "-m", "muse.cli", "serve", "--port", str(port),
                       stdout=log, stderr=subprocess.STDOUT)
        api = httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=90,
                           headers={"Authorization": f"Bearer {env['MUSE_TOKEN']}"})

        def healthy():
            assert server.poll() is None, "the server stopped"
            try:
                return api.get("/health").raise_for_status()
            except httpx.TransportError:
                return False

        _until(healthy, "the server")

        # A request waits for the job. Nobody has used any memory yet.
        answers = []
        body = {"model": "tiny", "input": "hello"}
        request = threading.Thread(target=lambda: answers.append(api.post("/v1/embeddings", json=body)))
        request.start()
        _until(lambda: names("waiting") == {"muse: tiny"}, "muse's place in the queue")
        card = api.get("/status").json()["pools"]["cuda"]
        assert [(c["name"], c["state"]) for c in card["claims"]] == [("job", "held"), ("muse: tiny", "waiting")]
        assert card["loadable_gb"] == pytest.approx(2.0)
        assert not answers

        # The job is killed; the request goes through without a retry.
        job.kill()
        request.join(60)
        assert [a.status_code for a in answers] == [200], answers and answers[0].text
        assert names("held") == {"muse: tiny"} and names("waiting") == set()

        # Speech needs the room; the idle model leaves at once.
        speech = claim_run("--gb", "8", "--rank", "10", "--name", "speech")
        _until(lambda: names("held") == {"speech"}, "speech to get the card")
        assert api.get("/status").json()["pools"]["cuda"]["models"] == []

        # Speech ends; the model comes back on the next request.
        speech.kill()
        assert api.post("/v1/embeddings", json=body).status_code == 200
        server.send_signal(signal.SIGTERM)
        server.wait(30)
        assert not list(store.directory.glob(f"{server.pid}-*.json"))  # removed, not just void
    except BaseException:
        log.flush()
        print((tmp_path / "serve.log").read_text()[-6000:])
        raise
    finally:
        for process in reversed(started):
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(20)
                except subprocess.TimeoutExpired:
                    process.kill()
            process.wait()
        log.close()
